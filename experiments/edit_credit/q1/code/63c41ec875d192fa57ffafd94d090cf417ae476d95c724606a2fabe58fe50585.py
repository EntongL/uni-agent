import torch
import triton
import triton.language as tl


@triton.jit
def _permute_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = batch_size * height * width * channels
    # out contiguous (B, H, W, C); o -> b, h, w, c
    # out[b,h,w,c] = x[b,c,h,w]   (permute(0,2,3,1) of x, values preserved)
    for base in range(pid * BLOCK, total, BLOCK * tl.num_programs(0)):
        o = base + tl.arange(0, BLOCK)
        mask = o < total
        c = o % channels
        w = (o // channels) % width
        hw = o // channels
        h = (hw // width) % height
        b = hw // (width * height)
        in_off = ((b * channels + c) * height + h) * width + w
        tl.store(out_ptr + o, tl.load(x_ptr + in_off, mask=mask, other=0),
                 mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        total = batch_size * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
