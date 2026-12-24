import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c) plane.
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * (H // 2) * (W // 2)

    oh = H // 2
    ow = W // 2

    for oy in tl.range(0, oh, BLOCK_H):
        for ox in tl.range(0, ow, BLOCK_W):
            # output tile rows/cols
            orow = oy + tl.arange(0, BLOCK_H)
            ocol = ox + tl.arange(0, BLOCK_W)
            # input rows for the 2x2 blocks: 2*orow and 2*orow+1
            irow0 = 2 * orow
            irow1 = 2 * orow + 1
            icol0 = 2 * ocol
            icol1 = 2 * ocol + 1

            mrow = (orow < oh)[:, None]
            mcol0 = (icol0 < W)[None, :]
            mcol1 = (icol1 < W)[None, :]

            v00 = tl.load(base + irow0[:, None] * W + icol0[None, :], mask=mrow & mcol0, other=float('-inf'))
            v01 = tl.load(base + irow0[:, None] * W + icol1[None, :], mask=mrow & mcol1, other=float('-inf'))
            v10 = tl.load(base + irow1[:, None] * W + icol0[None, :], mask=mrow & mcol0, other=float('-inf'))
            v11 = tl.load(base + irow1[:, None] * W + icol1[None, :], mask=mrow & mcol1, other=float('-inf'))

            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            tl.store(
                out_base + orow[:, None] * ow + ocol[None, :],
                m,
                mask=(orow < oh)[:, None] & (ocol < ow)[None, :],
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
