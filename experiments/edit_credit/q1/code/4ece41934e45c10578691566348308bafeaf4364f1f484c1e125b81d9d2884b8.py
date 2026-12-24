import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(
    x_ptr, y_ptr,
    R, C,
    RB: tl.constexpr, CB: tl.constexpr,
):
    # y[k, i] = x[i, k].  x logical [R, C], y logical [R, C].
    # x row-major: x[i,k] at i*C + k.  y row-major: y[k,i] at k*R + i.
    # 2D grid over output y tiles; load the transposed source tile.
    pid_k = tl.program_id(0)
    pid_i = tl.program_id(1)
    offs_k = pid_k * CB + tl.arange(0, CB)
    offs_i = pid_i * RB + tl.arange(0, RB)
    kmask = offs_k < R
    imask = offs_i < C
    mask = kmask[:, None] & imask[None, :]
    # source x[i, k] at x_ptr + i*C + k  -> indices (i=offs_i, k=offs_k)
    src = x_ptr + offs_i[None, :] * C + offs_k[:, None]
    tile = tl.load(src, mask=mask, other=0.0)
    # store y[k, i] at y_ptr + k*R + i
    dst = y_ptr + offs_k[:, None] * R + offs_i[None, :]
    tl.store(dst, tile, mask=mask)


@triton.jit
def _cumsum_kernel(
    y_ptr, out_ptr,
    K, R,
    K_BLOCK: tl.constexpr, R_BLOCK: tl.constexpr,
):
    # out[k, i] = sum_{j=0..k} y[j, i].  y/out logical [R, C], row-major, K rows.
    # cumsum over axis 0 (rows) for each fixed column i.
    # grid over i-blocks (axis1); each program loops over k-blocks (axis0)
    # carrying the running column sum.
    pid = tl.program_id(0)
    offs_i = pid * R_BLOCK + tl.arange(0, R_BLOCK)
    imask = offs_i < R
    carry = tl.zeros((R_BLOCK,), dtype=y_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, K_BLOCK):
        offs_k = k0 + tl.arange(0, K_BLOCK)
        kmask = offs_k < K
        mask = kmask[:, None] & imask[None, :]
        ptrs = y_ptr + offs_k[:, None] * R + offs_i[None, :]
        tile = tl.load(ptrs, mask=mask, other=0.0)
        acc = tl.cumsum(tile, axis=0) + carry[None, :]
        optrs = out_ptr + offs_k[:, None] * R + offs_i[None, :]
        tl.store(optrs, acc, mask=mask)
        carry += tl.sum(tile, axis=0)


def _pow2_cap(n, cap):
    p = 1
    while p < n:
        p *= 2
    return p if p < cap else cap


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.dim1]
        C = x.shape[self.dim2]
        y = torch.empty((R, C), device=x.device, dtype=x.dtype)
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)

        RB = _pow2_cap(R, 32)
        CB = _pow2_cap(C, 32)
        _transpose_kernel[(triton.cdiv(R, CB), triton.cdiv(C, RB))](
            x, y, R, C, RB, CB,
        )

        K_BLOCK = _pow2_cap(R, 32)
        R_BLOCK = _pow2_cap(C, 32)
        _cumsum_kernel[(triton.cdiv(C, R_BLOCK),)](
            y, out, R, C, K_BLOCK, R_BLOCK,
        )
        return out
