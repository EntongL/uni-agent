import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_vec_kernel(x_ptr, m_ptr,
                     C, H, W, NSP, B,
                     BS: tl.constexpr):
    """x: (B, C, H, W) contiguous, m: (C,) contiguous.
    m[c] = mean over all batches and spatial of x[b, c, :, :].
    grid: (1,) fixed. Each program loops tiles of channels via
    tl.num_programs(0); inner loop strides the B*NSP elements of a channel.
    """
    offs_c = tl.arange(0, BS)
    offs_s = tl.arange(0, BS)
    denom = (B * H * W).to(x_ptr.dtype.element_ty)

    for c0 in range(0, C, BS):
        c = c0 + offs_c
        acc = tl.zeros((BS,), dtype=x_ptr.dtype.element_ty)
        for b in range(0, B):
            base = (b * C + c0).to(tl.int64) * NSP
            for s in range(0, NSP, BS):
                v = tl.load(x_ptr + base + s + offs_s)
                acc += v
        mval = tl.sum(acc, axis=0) / denom
        tl.store(m_ptr + c, mval)


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr,
                   C,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C[i,j] = sum_k A[i,k]*B[k,j]; A = B = m (C,) contiguous."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = a_ptr + offs_m[:, None] * C + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * C + offs_n[None, :]

    a_mask = offs_m[:, None] < C
    b_mask = offs_n[None, :] < C

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for _ in range(0, C, BK):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * C

    c_ptrs = c_ptr + offs_m[:, None] * C + offs_n[None, :]
    c_mask = (offs_m[:, None] < C) & (offs_n[None, :] < C)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        NSP = H * W
        m = torch.empty((C,), dtype=x.dtype, device=x.device)

        BS = 32
        _pool_vec_kernel[(1,)](x, m, C, H, W, NSP, B, BS)

        out = torch.empty((C, C), dtype=x.dtype, device=x.device)
        BM2, BN2, BK2 = 64, 64, 32
        grid_mm = (triton.cdiv(C, BM2), triton.cdiv(C, BN2))
        _matmul_kernel[(grid_mm)](m, m, out, C, BM2, BN2, BK2)
        return out
