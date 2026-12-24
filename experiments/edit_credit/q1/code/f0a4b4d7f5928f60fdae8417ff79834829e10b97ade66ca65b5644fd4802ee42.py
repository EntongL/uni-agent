import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W,
    OH,
    OW,
    BLOCK_OW: tl.constexpr,
):
    # One program handles one (n, c, oh) output row of length OW.
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)

    # NCHW contiguous strides.
    in_base = n * C * H * W + c * H * W + oh * 2 * W
    out_base = n * C * OH * OW + c * OH * OW + oh * OW

    w = tl.arange(0, BLOCK_OW)
    r = tl.arange(0, 2)
    col = tl.arange(0, 2)

    # 4 window elements per output: in_r = 2*oh + r, in_c = 2*w + col.
    # offset shape (2, 2, BLOCK_OW)
    in_off = (r[:, None] * W) + (2 * w[None, :] + col[None, None])
    tile = tl.load(x_ptr + in_base + in_off)

    # reduce over the 2x2 window (r, col) -> (BLOCK_OW,)
    res = tl.max(tl.max(tile, axis=1), axis=0)

    tl.store(out_ptr + out_base + w, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OW = triton.next_power_of_2(OW)

        grid = (N, C, OH)
        _maxpool2d_kernel[grid](
            x,
            out,
            C,
            H,
            W,
            OH,
            OW,
            BLOCK_OW=BLOCK_OW,
        )
        return out
