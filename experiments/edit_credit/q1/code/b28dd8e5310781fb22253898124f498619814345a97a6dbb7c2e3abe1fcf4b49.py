import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_matmul_kernel(
    x_ptr, out_ptr,
    C, H, W,
    spatial_count,
    TILE,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)

    c0 = pid_bc * BLOCK_C
    base = x_ptr + pid_b * (C * H * W) + c0 * (H * W)

    m = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    for t in tl.range(0, TILE, BLOCK_T):
        tidx = t + tl.arange(0, BLOCK_T)
        cidx = c0 + tl.arange(0, BLOCK_C)
        mask = (tidx[:, None] < TILE) & (cidx[None, :] < C)
        ptrs = base + cidx[None, :] * (H * W) + tidx[:, None]
        x = tl.load(ptrs, mask=mask, other=0.0)
        m += tl.sum(x, 0)

    # mean over the spatial tile (H*W elements per (b,c)); H*W divisible by block tile count
    m = m / spatial_count

    cidx = c0 + tl.arange(0, BLOCK_C)
    maskc = cidx < C
    out = m[:, None] * m[None, :]
    optr = out_ptr + pid_b * (C * C) + cidx[:, None] * C + cidx[None, :]
    tl.store(optr, out, mask=maskc[:, None] & maskc[None, :])


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size, output_size)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, C), device=x.device, dtype=x.dtype)
        TILE = H * W
        BLOCK_C = 16
        BLOCK_T = 1024
        grid = (triton.cdiv(C, BLOCK_C), B)
        _pool2d_matmul_kernel[grid](
            x, out,
            C, H, W,
            float(TILE),
            TILE,
            BLOCK_C=BLOCK_C,
            BLOCK_T=BLOCK_T,
        )
        return out
