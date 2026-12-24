import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2x2_kernel(x_ptr, out_ptr,
                       H, W,
                       NC, OH, OW,
                       BLOCK: tl.constexpr):
    # grid: (256, NC); each program loops over output elements (flattened OH*OW)
    pid = tl.program_id(0)
    nc = tl.program_id(1)
    nprog = tl.num_programs(0)

    total = OH * OW
    base = nc * H * W

    for k in range(pid, total, nprog):
        oh = k // OW
        ow = k % OW

        irow = 2 * oh
        icol = 2 * ow

        a00 = base + irow * W + icol
        v00 = tl.load(x_ptr + a00)
        v01 = tl.load(x_ptr + a00 + 1)
        v10 = tl.load(x_ptr + a00 + W)
        v11 = tl.load(x_ptr + a00 + W + 1)

        res = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
        tl.store(out_ptr + base + k, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, c, h, w = x.shape
        oh = h // 2
        ow = w // 2
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

        grid = (256, n * c)
        _maxpool2x2_kernel[grid](x, out, h, w, n * c, oh, ow, BLOCK=1)
        return out
