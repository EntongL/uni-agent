import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_matmul_kernel(
    x_ptr, out_ptr,
    C, H, W,
    spatial_count,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)

    c0 = pid_bc * BLOCK_C
    base = x_ptr + pid_b * (C * H * W) + c0 * (H * W)

    m = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    for hh in tl.range(0, H, BLOCK_H):
        for ww in tl.range(0, W, BLOCK_W):
            hc = hh + tl.arange(0, BLOCK_H)
            wc = ww + tl.arange(0, BLOCK_W)
            cc = c0 + tl.arange(0, BLOCK_C)
            mask = (hc[:, None, None] < H) & (wc[None, :, None] < W) & (cc[None, None, :] < C)
            ptrs = base + cc[None, None, :] * (H * W) + hc[:, None, None] * W + wc[None, :, None]
            x = tl.load(ptrs, mask=mask, other=0.0)
            m += tl.sum(tl.sum(x, 1), 0)

    # mean over the spatial tile (H*W elements per (b,c)); H*W divisible by block tile count
    m = m / spatial_count

    cc = c0 + tl.arange(0, BLOCK_C)
    maskc = cc < C
    out = m[:, None] * m[None, :]
    optr = out_ptr + pid_b * (C * C) + cc[:, None] * C + cc[None, :]
    tl.store(optr, out, mask=maskc[:, None] & maskc[None, :])


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size, output_size)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, C), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        BLOCK_C = 32
        grid = (triton.cdiv(C, BLOCK_C), B)
        _pool2d_matmul_kernel[grid](
            x, out,
            C, H, W,
            float(H * W),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
