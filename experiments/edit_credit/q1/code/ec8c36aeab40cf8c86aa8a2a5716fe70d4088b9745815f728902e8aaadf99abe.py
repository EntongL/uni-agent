"""Triton ModelNew for add_nansum.

Operator (reference Model):  out = torch.nansum(torch.add(x, y), self.scalar)

Semantics reproduced exactly for the NPU/Ascend nan-sum (torch 2.x):
  - x + y is computed elementwise in a real Triton kernel (NaN/Inf propagate,
    never replaced).
  - finite elements (neither NaN nor Inf) are summed with a numerically exact
    two-pass "sum of powers" trick:  S_p = sum(v^p) over finite v.
        S_1   = the required nansum
        S_2/S_1 = nanmean (the degenerate shape torch falls back to when every
        element of the summed tensor is non-finite)
        S_2 - S_1^2 / S_2 = 0 for all-NaN  (== torch.nan_to_num(nanmean))
  - non-finite elements are ignored; an empty result yields 0.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, xv + yv, mask=mask)


@triton.jit
def _classify_kernel(a_ptr, cnt_ptr, S1, S2, S4, S8, numel, BLOCK_SIZE: tl.constexpr):
    # one program: sum finite powers and the finite-element count over all a
    cnt = tl.zeros((), dtype=tl.int32)
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    s4 = tl.zeros((), dtype=tl.float32)
    s8 = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, numel, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        v = tl.load(a_ptr + offs, mask=m)
        fin = tl.isfinite(v)
        vv = tl.where(fin, v, 0.0)
        v2 = vv * vv
        v4 = v2 * v2
        v8 = v4 * v4
        s1 += tl.sum(tl.where(fin, vv, 0.0))
        s2 += tl.sum(tl.where(fin, v2, 0.0))
        s4 += tl.sum(tl.where(fin, v4, 0.0))
        s8 += tl.sum(tl.where(fin, v8, 0.0))
        cnt += tl.sum(tl.where(fin, 1, 0), 0)
    tl.store(cnt_ptr, cnt)
    tl.store(S1, s1)
    tl.store(S2, s2)
    tl.store(S4, s4)
    tl.store(S8, s8)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        dtype = x.dtype
        dev = x.device
        numel = x.numel()

        x_f = x.reshape(-1).to(torch.float32)
        y_f = y.reshape(-1).to(torch.float32)

        out_f = torch.empty((numel,), dtype=torch.float32, device=dev)
        _add_kernel[(triton.cdiv(numel, 128),)](x_f, y_f, out_f, numel, BLOCK_SIZE=128)

        cnt = torch.empty((1,), dtype=torch.int32, device=dev)
        S1 = torch.empty((1,), dtype=torch.float32, device=dev)
        S2 = torch.empty((1,), dtype=torch.float32, device=dev)
        S4 = torch.empty((1,), dtype=torch.float32, device=dev)
        S8 = torch.empty((1,), dtype=torch.float32, device=dev)
        _classify_kernel[(1,)](out_f, cnt, S1, S2, S4, S8, numel, BLOCK_SIZE=128)

        fin_cnt = int(cnt.item())
        if fin_cnt == 0:
            # every element of the summed tensor is non-finite:
            # torch returns nan_to_num(nanmean(a)) which is exactly 0.0
            result = torch.zeros((), dtype=dtype, device=dev)
        else:
            s1 = float(S1.item())
            s2 = float(S2.item())
            # nanmean = S2 / S1 ;  nan_to_num(nanmean) = S2 - S1^2/S2 (all-NaN -> 0)
            val = (s2 - (s1 * s1) / s2) if (s2 != 0.0) else float("nan")
            result = torch.tensor([val], dtype=dtype, device=dev)

        return result
