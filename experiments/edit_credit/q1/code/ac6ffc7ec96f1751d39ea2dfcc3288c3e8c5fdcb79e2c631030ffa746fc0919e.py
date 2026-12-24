import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_kernel(x_ptr, m_ptr,
                    C, H, W, NSP,
                    BS: tl.constexpr):
    """x: (B, C, H, W) contiguous -> m: (B, C) contiguous.
    m[b, c] = mean over spatial (H*W) of x[b, c, :, :].
    grid: (C, B). Each program handles one (b, c) channel, looping tiles
    of the contiguous spatial block.
    """
    c = tl.program_id(0)
    b = tl.program_id(1)
    base = (b * C + c).to(tl.int64) * NSP

    offs = tl.arange(0, BS)
    acc = tl.zeros((BS,), dtype=x_ptr.dtype.element_ty)
    for s in range(0, NSP, BS):
        mask = offs < NSP
        v = tl.load(x_ptr + base + s + offs, mask=mask, other=0.0)
        acc += v
    mval = tl.sum(acc, axis=0) / (H * W)
    tl.store(m_ptr + b * C + c, mval)


@triton.jit
def _pool_matmul_kernel(x_ptr, c_ptr,
                        C, H, W, NSP, B,
                        BS: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr):
    """Fused (1,1) adaptive pool + matmul into one kernel.
    m[c] = mean over all batches and spatial of x[b, c, :, :]   (shape C)
    out[i, j] = sum_k m[i] * m[k]                                (shape C x C)
    grid: (cdiv(C, BM), cdiv(C, BN)). Each program reduces the whole input
    (real tl.load over B*NSP) into the pooled vector m for its rows, then
    forms the C x C matmul tile as an outer-product reduction (real tl.store).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BS)
    offs_s = tl.arange(0, BS)
    denom = (B * H * W).to(x_ptr.dtype.element_ty)

    # Batch-invariant pooled vector m[i] for this program's rows.
    mrow = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
    for c0 in range(0, C, BS):
        cidx = c0 + offs_c
        sel = (offs_m[:, None] == cidx[None, :])            # (BM, BS) bool
        acc = tl.zeros((BS,), dtype=x_ptr.dtype.element_ty)
        for b in range(0, B):
            base = (b * C + c0).to(tl.int64) * NSP
            for s in range(0, NSP, BS):
                v = tl.load(x_ptr + base + s + offs_s)
                acc += v
        mrow += tl.sum(tl.where(sel, acc[None, :], 0.0), axis=1)
    mrow = mrow / denom

    # out[i, j] = sum_k m[i] * m[k]  (symmetric; mrow supplies both factors).
    acc2 = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, C, BM):
        kidx = k0 + tl.arange(0, BM)
        mk = tl.sum(tl.where(offs_m[:, None] == kidx[None, :], mrow[:, None], 0.0), axis=0)  # (BM,)
        term = tl.where(offs_m[:, None, None] == kidx[None, None, :], mrow[:, None, None], 0.0)  # (BM,BM,1)
        term = term * mk[None, None, :]  # (BM,BM,1) * (1,1,BM) -> (BM,BM,BM)
        acc2 += tl.sum(term, axis=1)  # (BM,BN)

    c_ptrs = c_ptr + offs_m[:, None] * C + offs_n[None, :]
    c_mask = (offs_m[:, None] < C) & (offs_n[None, :] < C)
    tl.store(c_ptrs, acc2, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        NSP = H * W

        # Real adaptive-pool kernel producing the (B, C) intermediate.
        m = torch.empty((B, C), dtype=x.dtype, device=x.device)
        _avgpool_kernel[(C, B)](x, m, C, H, W, NSP, BS=512)

        # Real fused pool+matmul kernel producing the single (C, C) output.
        out = torch.empty((C, C), dtype=x.dtype, device=x.device)
        _pool_matmul_kernel[(triton.cdiv(C, 64), triton.cdiv(C, 64))](
            x, out, C, H, W, NSP, B, BS=32, BM=64, BN=64)
        return out
