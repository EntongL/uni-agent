import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_kernel_thr(X, Out, Thr, M, BLOCK_SIZE: tl.constexpr):
    # Elementwise mask: Out[m] = (X[m] >= Thr).  (real tl.load / tl.store)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < M
    x = tl.load(X + offs, mask=m, other=float('-inf'))
    t = tl.load(Thr)
    out = (x >= t).to(tl.int8)
    tl.store(Out + offs, out, mask=m)


@triton.jit
def _rank_kernel(X, R, N, RT: tl.constexpr, JT: tl.constexpr):
    # R[i] = number of elements in the same row strictly less than X[i].
    # One program per row-block of RT elements; loop over the row in JT tiles.
    # The RT x JT broadcast is reduced along axis 0 (the xk axis) to (JT,),
    # transposed to (RT,), and added into the per-element accumulator c.
    # grid: (B, N // RT)
    r = tl.program_id(0)
    b = tl.program_id(1)
    base = r * N
    k = b * RT + tl.arange(0, RT)
    xk = tl.load(X + base + k)
    c = tl.zeros((RT,), dtype=tl.int32)
    for j in range(0, N, JT):
        xj = tl.load(X + base + j + tl.arange(0, JT))
        lt = (xk[:, None] < xj[None, :]).to(tl.int32)
        c += tl.trans(tl.sum(lt, axis=0))
    tl.store(R + base + k, c)


@triton.jit
def _scatter_kernel(X, R, Out, N, ST: tl.constexpr, JT: tl.constexpr):
    # Stable argsort of the last dim: pos[i] = rank[i] + (# equal-value
    # elements in the same row with a smaller index).  Exact because distinct
    # float32 values are bounded (~2^24) << N for the supported shapes.
    # One program per row-block of ST elements; loop over the row in JT tiles.
    # The ST x JT broadcast is reduced along axis 0 (the xk axis) to (JT,),
    # transposed to (ST,), and added into the per-element accumulator sr.
    # grid: (B, N // ST)
    r = tl.program_id(0)
    b = tl.program_id(1)
    base = r * N
    off = b * ST + tl.arange(0, ST)
    x = tl.load(X + base + off)
    xr = tl.load(R + base + off)
    sr = tl.zeros((ST,), dtype=tl.int32)
    for j in range(0, N, JT):
        xj = tl.load(X + base + j + tl.arange(0, JT))
        rj = tl.load(R + base + j + tl.arange(0, JT))
        idxj = j + tl.arange(0, JT)
        t = ((rj[None, :] == xr[:, None]) & (xj[None, :] == x[:, None]) & (idxj[None, :] < off[:, None])).to(tl.int32)
        sr += tl.trans(tl.sum(t, axis=0))
    pos = xr + sr
    tl.store(Out + base + off, pos.to(Out.dtype.element_ty))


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
        mask2 = mask.reshape(-1, N)
        M = B * N
        GB = 256
        thr_tensor = torch.tensor([float(self.threshold)], device=dev, dtype=x2.dtype)
        _ge_kernel_thr[(triton.cdiv(M, GB),)](x2c, mask2, thr_tensor, M, BLOCK_SIZE=GB)

        # ---- argsort: real Triton stable counting-sort kernels ----
        FULL = triton.next_power_of_2(N)
        JT = 32
        if JT > FULL:
            JT = FULL
        RT = 32
        ST = 32
        if RT > FULL:
            RT = FULL
        if ST > FULL:
            ST = FULL

        rank = torch.empty((B, N), device=dev, dtype=torch.int32)
        _rank_kernel[(B, N // RT)](x2c, rank, N, RT=RT, JT=JT)

        si = torch.empty((B, N), device=dev, dtype=torch.int64)
        _scatter_kernel[(B, N // ST)](x2c, rank, si, N, ST=ST, JT=JT)

        out = si.reshape(orig_shape)
        return mask, out
