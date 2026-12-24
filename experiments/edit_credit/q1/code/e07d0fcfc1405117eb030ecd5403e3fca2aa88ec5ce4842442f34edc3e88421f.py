import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c) plane, full HxW grid of 2x2 blocks.
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * C + c) * H * W

    # Output spatial dims
    oh = H // 2
    ow = W // 2

    for oy in tl.range(0, oh, BLOCK_H):
        for ox in tl.range(0, ow, BLOCK_W):
            # input block indices: rows 2*oy .. 2*oy+BLOCK_H*2-1
            h0 = 2 * oy
            w0 = 2 * ox
            # gather 2x2 blocks: shape (BLOCK_H, 2, BLOCK_W, 2)
            row_idx = h0 + tl.arange(0, BLOCK_H) * 2
            col_idx = w0 + tl.arange(0, BLOCK_W) * 2
            r0 = row_idx[:, None, None, None]
            r1 = r0 + 1
            c0 = col_idx[None, None, :, None]
            c1 = c0 + 1
            # load four quadrants
            v00 = tl.load(base + r0 * W + c0, mask=(row_idx < H)[:, None, None] & (col_idx < W)[None, None, :], other=float('-inf'))
            v01 = tl.load(base + r0 * W + c1, mask=(row_idx < H)[:, None, None] & ((col_idx + 1) < W)[None, None, :], other=float('-inf'))
            v10 = tl.load(base + r1 * W + c0, mask=((row_idx + 1) < H)[:, None, None] & (col_idx < W)[None, None, :], other=float('-inf'))
            v11 = tl.load(base + r1 * W + c1, mask=((row_idx + 1) < H)[:, None, None] & ((col_idx + 1) < W)[None, None, :], other=float('-inf'))
            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            out_base = out_ptr + (n * C + c) * oh * ow
            tl.store(
                out_base + (oy + tl.arange(0, BLOCK_H))[:, None] * ow + (ox + tl.arange(0, BLOCK_W))[None, :],
                m,
                mask=(tl.arange(0, BLOCK_H) < oh)[:, None] & (tl.arange(0, BLOCK_W) < ow)[None, :],
            )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        grid = (N, C)
        _maxpool2d_kernel[grid](
            x, out, N, C, H, W,
            BLOCK_H=2, BLOCK_W=2,
        )
        return out
