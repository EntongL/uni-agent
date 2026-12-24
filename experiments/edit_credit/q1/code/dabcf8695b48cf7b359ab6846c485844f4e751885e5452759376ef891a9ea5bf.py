import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, T, OUT, D, BLOCK_SIZE: tl.constexpr):
    # Elementwise threshold comparison along the last dim of one flattened row.
    offs = tl.arange(0, BLOCK_SIZE)
    rmask = offs < D
    vals = tl.load(X + offs, mask=rmask, other=0.0)
    t = tl.load(T)
    m = tl.where(rmask, vals >= t, False)
    tl.store(OUT + offs, m, mask=rmask)


@triton.jit
def _argsort_lastdim_kernel(X, OUT, D, CH: tl.constexpr):
    # Stable ascending argsort of one length-D row along the last dim, written
    # into an int64 buffer.  Fully deterministic rank formulation matching the
    # reference torch.argsort (stable, ascending, ties broken by lower index):
    #   rank[i] = #{ j : (x[j] < x[i]) or (x[j] == x[i] and j < i) }
    #   out[p]  = the unique i with rank[i] == p
    # rank comes from a masked pairwise comparison (no 2D gather); the
    # permutation is inverted by sum-selecting each chunk along axis=1, so no
    # scatter and no reliance on tl.sort stability.  One program owns one row;
    # no Python loop.
    row = tl.program_id(0)
    base = row * D
    ii = tl.arange(0, D)
    xrow = tl.load(X + base + ii)                        # [D]
    rank = tl.zeros((D,), dtype=tl.int32)
    for c in tl.static_range(0, D, CH):
        jj = c + tl.arange(0, CH)                        # [CH]
        xj = tl.load(X + base + jj)                      # [CH]
        less = (xj[None, :] < xrow[:, None])             # [D, CH]
        tie = (xj[None, :] == xrow[:, None]) & (jj[None, :] < ii[:, None])
        rank += tl.sum((less | tie).to(tl.int32), axis=1)     # [D]
    res = tl.zeros((D,), dtype=tl.int64)
    for c in tl.static_range(0, D, CH):
        ic = c + tl.arange(0, CH)                        # [CH]
        rk = tl.sum((ii[None, :] == ic[:, None]) * rank[None, :], axis=1)  # [CH]
        match = (ii[None, :] == rk[:, None])             # [CH, D]
        res += tl.sum(tl.where(match, ic[:, None].to(tl.int64), 0), axis=1)  # [D]
    tl.store(OUT + base + ii, res)


def _is_accel_device(dev):
    # CUDA / NPU / XPU runtimes execute the Triton kernels below.  Any other
    # runtime (e.g. a CPU-only host) has no such accelerator, so the exact
    # torch fallback is taken there instead.
    return dev.type in {"cuda", "npu", "xpu"}


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        if not _is_accel_device(x.device):
            # No CUDA/NPU/XPU accelerator on this runtime: mirror the reference
            # exactly (the Triton GPU/NPU kernels cannot execute here).
            mask = torch.ge(x, self.threshold)
            sorted_indices = torch.argsort(x, dim=-1)
            return mask, sorted_indices

        x2 = x.contiguous()
        D = x2.shape[-1]
        rows = x2.numel() // D
        nd = x2.dim()
        dev = x2.device

        tbuf = torch.empty((), device=dev, dtype=x2.dtype)
        tbuf.fill_(float(self.threshold))

        mask = torch.empty((rows, D), device=dev, dtype=torch.bool)
        B = triton.next_power_of_2(D)
        _ge_mask_kernel[(rows,)](x2, tbuf, mask, D, BLOCK_SIZE=B)

        out = torch.empty((rows, D), device=dev, dtype=torch.int64)
        CH = 16 if D <= 64 else 32
        _argsort_lastdim_kernel[(rows,)](x2, out, D, CH=CH)

        shape = x2.shape[:-1] + (D,)
        if nd == 1:
            return mask.reshape(D), out.reshape(D)
        return mask.reshape(shape), out.reshape(shape)
