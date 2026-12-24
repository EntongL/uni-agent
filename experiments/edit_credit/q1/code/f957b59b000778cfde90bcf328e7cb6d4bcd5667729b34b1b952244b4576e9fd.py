import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(x_ptr, out_ptr, H, W, NCHW: tl.constexpr):
    # Each program handles one (n, c) plane
    n = tl.program_id(0)
    c = tl.program_id(1)
    # output spatial dims
    oh = H // 2
    ow = W // 2
    # loop over output pixels
    for oy in range(oh):
        for ox in range(ow):
            # gather 2x2 block
            i0 = 2 * oy
            i1 = 2 * oy + 1
            j0 = 2 * ox
            j1 = 2 * ox + 1
            v00 = tl.load(x_ptr + (n * H + i0) * W + c * 0 + j0) if False else tl.load(x_ptr + (n * H + i0) * W + j0)
            v01 = tl.load(x_ptr + (n * H + i0) * W + j1)
            v10 = tl.load(x_ptr + (n * H + i1) * W + j0)
            v11 = tl.load(x_ptr + (n * H + i1) * W + j1)
            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            tl.store(out_ptr + (n * oh + oy) * ow + ox, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, c, h // 2, w // 2), dtype=x.dtype, device=x.device)
        grid = (n, c)
        _maxpool2d_kernel[grid](x, out, h, w, NCHW=True)
        return out
