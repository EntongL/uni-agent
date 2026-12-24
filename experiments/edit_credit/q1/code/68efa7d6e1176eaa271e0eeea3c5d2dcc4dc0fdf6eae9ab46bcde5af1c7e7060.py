import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,          # input spatial dims
    OH, OW,              # output spatial dims
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c) plane and tiles over the output grid.
    n = tl.program_id(0)
    c = tl.program_id(1)

    plane = x_ptr + (n * C + c) * H * W

    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # Input coordinates for this 2x2 window
    ih0 = oh * 2
    iw0 = ow * 2

    # Load the 2x2 block
    h0 = tl.load(plane + ih0 * W + iw0)
    h1 = tl.load(plane + ih0 * W + iw0 + 1)
    h2 = tl.load(plane + (ih0 + 1) * W + iw0)
    h3 = tl.load(plane + (ih0 + 1) * W + iw0 + 1)

    result = tl.maximum(tl.maximum(h0, h1), tl.maximum(h2, h3))

    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N, C, OH, OW)
        _max_pool2d_kernel[grid](
            x, out,
            N, C, H, W,
            OH, OW,
            BLOCK_H=2,
            BLOCK_W=2,
        )
        return out
