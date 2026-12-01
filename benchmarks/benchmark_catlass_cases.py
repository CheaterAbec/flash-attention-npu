"""Compare installed CATLASS releases with the FA4 FlexAttention case matrix."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
import json
import math
import os
from pathlib import Path
import statistics
import subprocess


MASKS = (
    "none", "window", "documents", "identity", "block_diagonal", "mini_causal",
    "prefix_lm", "dilated_sliding_window", "document", "ima", "packed_aux",
    "causal", "block_causal", "sliding_window", "global_packed_doc",
    "global_ima", "global_causal_window",
)
LENGTHS = (2048, 4096, 8192, 16384, 65536, 65535)
QWEN_LENGTH = 57806
QWEN_SPANS = (
    (8, 4104), (4110, 8206), (8212, 12308), (12314, 16410), (16416, 20512),
    (20518, 24614), (24620, 28716), (28722, 32818), (32824, 36920),
    (36927, 41023), (41422, QWEN_LENGTH),
)
WARMUP = 1
TRIALS = 3


@dataclass(frozen=True)
class Case:
    mask: str
    layout: str
    length: int
    phase: str
    backend: str = "catlass-bf16"

    @property
    def name(self):
        prefix = f"{self.mask}_{self.layout}_s{self.length}_{self.phase}"
        return prefix if self.length != QWEN_LENGTH else f"{prefix}:{self.backend}"


def cases():
    for mask in MASKS:
        for layout in ("BSND", "TND"):
            for length in LENGTHS:
                for phase in ("forward", "backward"):
                    yield Case(mask, layout, length, phase)
    for backend in ("catlass-bf16", "catlass-mxfp8", "piecewise-bf16"):
        yield Case("qwen_image_2_1_block_causal", "BSND", QWEN_LENGTH, "forward", backend)


def matrix_mask(name, length, device):
    from catlass import tla
    from flash_attn_npu_4.catlass_dsl import builtin
    from flash_attn_npu_4.catlass_dsl.mods import MaskMod
    from tests.catlass_dsl.mask_mod_definitions import get_mask_pair, make_mask_aux

    if name == "window":
        return builtin.sliding_window(128), ()
    if name == "documents":
        @tla.jit
        def documents(b, h, q, k, info, aux, scalars):
            return q // 64 == k // 64

        return MaskMod(documents, broadcast_batch=True, broadcast_head=True), ()

    mask = get_mask_pair(name, window_size=128)
    aux = make_mask_aux(name, batch=1, heads=24, length=length)
    return mask, tuple(t.to(device) for t in aux)


def prepare_matrix(case, device):
    import torch
    from flash_attn_npu_4.catlass_dsl import (
        compute_block_sparsity,
        flash_attn_func,
        flash_attn_varlen_func,
    )
    from flash_attn_npu_4.catlass_dsl.block_sparsity import transpose_block_sparsity

    length = case.length
    generator = torch.Generator().manual_seed(7)
    backward = case.phase == "backward"
    packed = case.layout == "TND"
    shape = (length, 24, 128) if packed else (1, length, 24, 128)

    def tensor():
        return torch.randn(shape, generator=generator).bfloat16().to(device)

    inputs = tuple(tensor().requires_grad_(backward) for _ in range(3))
    tangent = tensor() if backward else None
    cu = torch.tensor([0, length], dtype=torch.int32, device=device) if packed else None
    kwargs = {}
    if packed:
        kwargs.update(
            cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=length, max_seqlen_k=length,
        )
    if case.mask != "none":
        mask, aux = matrix_mask(case.mask, length, device)
        heads = None if mask.broadcast_head else 24
        blocks = compute_block_sparsity(
            128, 128, 1, heads, length, length, mask, aux, device,
            cu_seqlens_q=cu, cu_seqlens_k=cu,
        )
        kwargs.update(mask_mod=mask, aux_tensors=aux, block_sparse_tensors=blocks)
        if backward:
            kwargs["block_sparse_tensors_bwd"] = transpose_block_sparsity(
                blocks, batch_size=1, num_heads=24, seqlen_q=length, seqlen_k=length,
                cu_seqlens_q=cu, cu_seqlens_k=cu,
            )

    entry = flash_attn_varlen_func if packed else flash_attn_func

    def forward():
        return entry(*inputs, **kwargs)[0]

    def prepare():
        if not backward:
            return forward
        out = forward()
        return lambda: torch.autograd.grad(out, inputs, tangent)

    return prepare, shape


def qwen_metadata(device):
    import torch
    from catlass import tla
    from flash_attn_npu_4.catlass_dsl import compute_block_sparsity
    from flash_attn_npu_4.catlass_dsl.mods import MaskMod

    @tla.jit
    def block_causal(b, h, q, kv, info, aux, scalars):
        visible = tla.Bool(False)
        length = tla.Int64(aux[0].shape[0])
        if (q < length) & (kv < length):
            q_block = aux[0][q]
            kv_block = aux[0][kv]
            same_block = (q_block >= 0) & (q_block == kv_block)
            visible = ((q >= kv) | same_block) & (aux[1][b, q] != 0) & (aux[1][b, kv] != 0)
        return visible

    @tla.jit
    def mapped(b, h, q, kv, info, aux, scalars):
        q_global = aux[0][q].to(tla.Int64)
        kv_global = aux[1][kv].to(tla.Int64)
        visible = (q_global >= tla.Int64(0)) & (kv_global >= tla.Int64(0))
        if visible:
            visible = block_causal(tla.Int32(0), aux[2][h], q_global, kv_global, info, aux[3:], scalars)
        return visible

    block_ids = torch.full((QWEN_LENGTH,), -1, dtype=torch.int32)
    for block_id, (start, end) in enumerate(QWEN_SPANS):
        block_ids[start:end] = block_id
    positions = torch.arange(QWEN_LENGTH, dtype=torch.int64, device=device)
    heads = torch.arange(32, dtype=torch.int64, device=device)
    valid = torch.ones((1, QWEN_LENGTH), dtype=torch.int32, device=device)
    aux = (positions, positions.clone(), heads, block_ids.to(device), valid)
    mask = MaskMod(mapped, broadcast_batch=True, broadcast_head=True)
    blocks = compute_block_sparsity(
        128, 128, None, None, QWEN_LENGTH, QWEN_LENGTH, mask, aux, device,
    )
    counts = (int(blocks.full_block_cnt.cpu().sum()), int(blocks.mask_block_cnt.cpu().sum()))
    if counts != (115142, 772):
        raise ValueError(f"Qwen block counts differ from CASES.md: {counts}")
    return dict(mask_mod=mask, aux_tensors=aux, block_sparse_tensors=blocks)


def quantize_chunks(tensor, quantize, device):
    import torch

    values, scales = [], []
    # Multiples of 64 preserve the V scale groups across CPU chunks.
    for chunk in tensor.split(1024, dim=0):
        value, scale = quantize(chunk)
        # Transfer FP8 bit patterns without using an NPU conversion kernel.
        values.append(value.view(torch.uint8))
        scales.append(scale)
    return (
        torch.cat(values).unsqueeze(0).to(device).view(torch.float8_e4m3fn),
        torch.cat(scales).unsqueeze(0).to(device),
    )


def prepare_qwen(case, device):
    import torch
    import torch_npu
    from flash_attn_npu_4 import BlockScales
    from flash_attn_npu_4.catlass_dsl import flash_attn_func
    from tests.catlass_dsl.mxfp8_reference import quantize_qk, quantize_v

    generator = torch.Generator().manual_seed(20261111)
    shape = (1, QWEN_LENGTH, 32, 128)
    q = torch.randn(shape, generator=generator).bfloat16()
    k = torch.randn(shape, generator=generator).bfloat16()
    packed = torch.randn((1, QWEN_LENGTH, 3, 32, 128), generator=generator).bfloat16()
    scale = 128**-0.5
    kwargs = {}
    if case.backend == "catlass-mxfp8":
        q, qs = quantize_chunks(q[0], quantize_qk, device)
        k, ks = quantize_chunks(k[0], quantize_qk, device)
        v, vs = quantize_chunks(packed[0, :, 2], quantize_v, device)
        kwargs["scales"] = BlockScales(qs, ks, vs)
    else:
        q, k, v = q.to(device), k.to(device), packed.to(device)[:, :, 2]
    if case.backend != "piecewise-bf16":
        kwargs.update(qwen_metadata(device))

        def forward():
            return flash_attn_func(q, k, v, softmax_scale=scale, **kwargs)[0].flatten(2).contiguous()

    else:
        causal = torch.ones((2048, 2048), dtype=torch.bool).triu_(1).to(device)
        spans = []
        previous = 0
        for start, end in QWEN_SPANS:
            if previous < start:
                spans.append((previous, start, True))
            spans.append((start, end, False))
            previous = end

        def forward():
            q_bsh, k_bsh, v_bsh = (t.flatten(2).contiguous() for t in (q, k, v))
            outputs = [
                torch_npu.npu_fusion_attention(
                    q_bsh[:, start:end], k_bsh[:, :end], v_bsh[:, :end], 32, "BSH",
                    scale=scale, sparse_mode=3 if masked else 0,
                    atten_mask=causal if masked else None,
                )[0]
                for start, end, masked in spans
            ]
            return torch.cat(outputs, dim=1).contiguous()

    return lambda: forward, (1, QWEN_LENGTH, 4096)


def measure(case, device, *, warmup=WARMUP, trials=TRIALS):
    import torch

    prepare, shape = (
        prepare_qwen(case, device) if case.length == QWEN_LENGTH else prepare_matrix(case, device)
    )
    result = prepare()()
    torch.npu.synchronize()
    outputs = result if isinstance(result, tuple) else (result,)
    for out in outputs:
        # Keep validation independent of the CANN built-in operator package.
        if tuple(out.shape) != shape or not bool(torch.isfinite(out.detach().cpu()).all().item()):
            raise ValueError("unexpected output shape or non-finite values during validation")
    del outputs, out, result
    for _ in range(warmup):
        prepare()()
    torch.npu.synchronize()

    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    times = []
    for _ in range(trials):
        work = prepare()
        torch.npu.synchronize()
        start.record()
        result = work()
        end.record()
        end.synchronize()
        duration = start.elapsed_time(end)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"timing event returned {duration}")
        times.append(duration)
        del work, result
    return dict(samples_ms=times, median_ms=statistics.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list matching cases without an NPU")
    parser.add_argument("--case", action="append", default=[], help="case glob, repeatable")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--output", type=Path, help="new JSONL file for per-case results")
    args = parser.parse_args()
    selected = [
        case for case in cases()
        if not args.case or any(fnmatchcase(case.name, pattern) for pattern in args.case)
    ]
    if not selected:
        parser.error("no matching benchmark cases")
    if args.list:
        print("\n".join(case.name for case in selected))
        return 0
    if args.output is None:
        parser.error("--output is required to run benchmarks")
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be nonnegative and --trials must be positive")
    if os.environ.get("CANNSIM_ARCH") or os.environ.get("CAMODEL_LOG_PATH"):
        parser.error("performance timing requires a physical NPU")

    import catlass
    import torch
    import torch_npu

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.empty(1, device=device)
    torch.npu.synchronize()
    if "Ascend950" not in torch.npu.get_device_name():
        parser.error("the FA4 CATLASS comparison requires Ascend 950")
    free_hbm, total_hbm = torch.npu.mem_get_info(device)
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    context = dict(
        revision=revision, catlass=catlass.__version__, torch=torch.__version__,
        torch_npu=torch_npu.__version__, device_type=torch.npu.get_device_name(),
        device_index=args.device, cann_root=os.environ.get("ASCEND_HOME_PATH"),
        opp_root=os.environ.get("ASCEND_OPP_PATH"), warmup=args.warmup, trials=args.trials,
        initial_free_hbm_bytes=free_hbm, total_hbm_bytes=total_hbm,
    )
    failures = 0
    with args.output.open("x", buffering=1) as output:
        for case in selected:
            row = dict(context, **asdict(case), case=case.name)
            try:
                row.update(status="ok", **measure(case, device, warmup=args.warmup, trials=args.trials))
            except (RuntimeError, ValueError, NotImplementedError) as error:
                failures += 1
                row.update(status="error", error=str(error))
                torch.npu.empty_cache()
            output.write(json.dumps(row) + "\n")
            print(case.name, row["status"], row.get("median_ms", ""), flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
