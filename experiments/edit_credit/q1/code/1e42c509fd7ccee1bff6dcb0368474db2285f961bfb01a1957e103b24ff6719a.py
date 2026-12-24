import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_norm_kernel(X_ptr, OUT_ptr, N, p, eps, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the whole flattened tensor to ||x||_p.
    # |x|^p is computed as exp(p*log(|x|)) guarded at |x|==0.
    total = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0)
        xa = tl.abs(x)
        pos = (xa > 0) & mask
        lg = tl.where(pos, tl.log(xa), 0.0)
        xpowp = tl.exp(p * lg)
        xpowp = tl.where(pos, xpowp, 0.0)
        total += tl.sum(xpowp, 0)
    invp = 1.0 / p
    safe_total = tl.where(total > 0, total, 1.0)
    norm = tl.exp(invp * tl.log(safe_total))
    norm = tl.where(total > 0, norm, eps)
    tl.store(OUT_ptr, norm)


@triton.jit
def _finalize_kernel(X_ptr, W_ptr, B_ptr, NORM_ptr, OUT_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)
    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    norm = tl.load(NORM_ptr)
    xn = x / norm
    res = b[None, :] + xn * w[None, :]
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, weight, bias):
        p = float(self.p)
        eps = 1e-12
        x2 = x.contiguous()
        M, N = x2.shape
        total = M * N

        norm_buf = torch.empty((), device=x2.device, dtype=torch.float32)

        NB = 1024
        _global_norm_kernel[(1,)](x2, norm_buf, total, p, eps, BLOCK_SIZE=NB)

        out = torch.empty_like(x2)
        BM = 32
        BN = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _finalize_kernel[grid](x2, weight, bias, norm_buf, out, M, N,
                               BLOCK_M=BM, BLOCK_N=BN)
        return out
