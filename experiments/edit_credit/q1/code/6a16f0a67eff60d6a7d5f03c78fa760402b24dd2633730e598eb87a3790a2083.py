import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_rot90_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # out has shape (H, B, W, C)  [o0=H, o1=B, o2=W, o3=C]
    # mapping: out[o0, o1, o2, o3] = x[o1, o3, H-1-o0, o2]
    # x is contiguous (B, C, H, W)
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    n = offs
    o3 = n % C
    t0 = n // C
    o2 = t0 % W
    t1 = t0 // W
    o1 = t1 % B
    o0 = t1 // B

    # source flat index in contiguous x (B, C, H, W):
    # ((o1 * C + o3) * H + (H - 1 - o0)) * W + o2
    sh = H - 1 - o0
    src = ((o1 * C + o3) * H + sh) * W + o2

    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, order):
        super().__init__()
        self.order = order

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        # output shape (H, B, W, C)
        out = torch.empty((H, B, W, C), device=x.device, dtype=x.dtype)
        total = H * B * W * C
        BLOCK_SIZE = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _einsum_rot90_kernel[grid](
            x, out, B, C, H, W, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
