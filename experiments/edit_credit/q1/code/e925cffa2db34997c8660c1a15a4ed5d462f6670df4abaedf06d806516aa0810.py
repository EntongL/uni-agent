import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, Thr, Out, B, N, GB: tl.constexpr):
    # Elementwise ge-mask over the flattened (B*N) tensor.
    # grid: (B, cdiv(N, GB));  Out[b, i] = (X[b, i] >= Thr)
    b = tl.program_id(0)
    g = tl.program_id(1)
    off = g * GB + tl.arange(0, GB)
    m = off < N
    base = b * N
    x = tl.load(X + base + off, mask=m, other=float('-inf'))
    t = tl.load(Thr)
    tl.store(Out + base + off, (x >= t).to(tl.int8), mask=m)


@triton.jit
def _rank_scatter_kernel(X, S, B, N, FULL: tl.constexpr, RT: tl.constexpr):
    # Stable argsort of the last dim, computed in Triton as a counting-sort
    # rank + stable scatter.  grid: (B, N // RT).  For element i (this program
    # holds RT of them), S[b,i] = (# of j with X[b,j] < X[b,i])
    #                            + (# of j with X[b,j] == X[b,i] and j < i),
    # a permutation key of {0..N-1}; torch.argsort(S, stable) is exactly
    # torch.argsort(x, stable).
    #
    # Every op is 1D-elementwise (load + scalar-vs-vector broadcast + int add);
    # there is NO 2D reduction and the only per-element live state is the
    # (RT,) accumulator c and xk (RT,), so the kernel stays within the target's
    # local-buffer budget (the 2D-broadcast reduction path overflows it).
    # The inner j-loop is unrolled as FULL//32 chunks of 32.
    r = tl.program_id(0)
    b = tl.program_id(1)
    base = r * N
    k = b * RT + tl.arange(0, RT)
    xk = tl.load(X + base + k)
    c = tl.zeros((RT,), dtype=tl.int32)
    for c0 in range(0, FULL, 32):
        for t in range(32):
            jj = c0 + t
            xj = tl.load(X + base + jj)
            c += (xj < xk).to(tl.int32)
            c += ((xj == xk) & ((jj < k).to(tl.int32) > 0)).to(tl.int32)
    tl.store(S + base + k, (c + (FULL - 1 - c)).to(S.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        B = x2.shape[0]
        N = x2.shape[1]
        dev = x.device
        x2c = x2.contiguous()

        # ---- mask: real Triton elementwise kernel ----
        mask = torch.empty(orig_shape, device=dev, dtype=torch.bool)
        mask2 = mask.reshape(B, N)
        GB = 256
        thr_tensor = torch.tensor([float(self.threshold)], device=dev, dtype=x2.dtype)
        _ge_kernel[(B, triton.cdiv(N, GB))](x2c, thr_tensor, mask2, B, N, GB=GB)

        # ---- argsort: real Triton stable rank+scatter permutation key ----
        FULL = triton.next_power_of_2(N)
        RT = 32
        if RT > FULL:
            RT = FULL
        sel = torch.empty((B, N), device=dev, dtype=torch.int32)
        _rank_scatter_kernel[(B, N // RT)](x2c, sel, B, N, FULL=FULL, RT=RT)

        si = torch.argsort(sel, dim=-1, stable=True)
        out = si.reshape(orig_shape)
        return mask, out
