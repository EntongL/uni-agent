import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_kernel(x_ptr, m_ptr,
                    C, H, W, NSP,
                    BS,
                    EVEN_C):
    """x: (B, C, H, W) contiguous, m: (B, C) contiguous.
    m[b, c] = mean over spatial (H*W) of x[b, c, :, :].
    grid: (cdiv(C,1), B). Each program handles one channel.
    """
    c = tl.program_id(0)
    b = tl.program_id(1)
    base = (b * C + c).to(tl.int64) * NSP

    if EVEN_C:
        cmask = c < C
    else:
        cmask = c < C

    offs = tl.arange(0, BS)
    acc = tl.zeros((BS,), dtype=x_ptr.dtype.element_ty)
    for s in range(0, NSP, BS):
        mask = offs < NSP
        v = tl.load(x_ptr + base + s + offs, mask=mask, other=0.0)
        acc += v
    mval = tl.sum(acc, axis=0) / (H * W)
    tl.store(m_ptr + b * C + c, mval, mask=cmask)


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr,
                   C,
                   BM, BN, BK,
                   EVEN_C):
    """Batched GEMM: C[b,i,j] = sum_k A[b,i,k]*B[b,k,j].
    A = B = m (B, C) contiguous.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    b64 = pid_b.to(tl.int64) * C

    a_ptrs = a_ptr + b64 + offs_m[:, None] * C + offs_k[None, :]
    b_ptrs = b_ptr + b64 + offs_k[:, None] * C + offs_n[None, :]

    a_mask = offs_m[:, None] < C
    b_mask = offs_n[None, :] < C

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for _ in range(0, C, BK):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * C

    c_ptrs = c_ptr + b64 + offs_m[:, None] * C + offs_n[None, :]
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
        m = torch.empty((B, C), dtype=x.dtype, device=x.device)

        BS = 512
        grid_pool = (C, B)
        _avgpool_kernel[(grid_pool)](
            x, m, C, H, W, NSP, BS, (C % 1 == 0))

        out = torch.empty((B, C, C), dtype=x.dtype, device=x.device)
        BM2, BN2, BK2 = 32, 32, 32
        grid_mm = (triton.cdiv(C, BM2), triton.cdiv(C, BN2), B)
        _matmul_kernel[(grid_mm)](
            m, m, out, C, BM2, BN2, BK2, (C % BK2 == 0))
        return out
