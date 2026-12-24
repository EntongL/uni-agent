import torch
import triton
import triton.language as tl


@triton.jit
def _permute_banded_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # Output layout: (batch, height, width, channels)  == torch.permute(x, (0,2,3,1))
    # For each (b, h, w, c):
    #   out = x[b,c,h,w] ^ x[b,c,h,(w-1+width)%width]
    #         if ((w % 128) // 16) % 2 == 0 else 0
    # i.e. a banded bitwise_xor of the width-neighbor along the width axis,
    # active on 8-of-16 width blocks within each 128-block.
    total = batch_size * height * width * channels
    for off in range(0, total, BLOCK * tl.num_programs(0)):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        hw = idx // channels
        w = hw % width
        h = (hw // width) % height
        b = hw // (width * height)
        # current value x[b,c,h,w]
        x_idx = ((b * channels + c) * height + h) * width + w
        cur = tl.load(x_ptr + x_idx, mask=mask, other=0)
        # width-neighbor (w-1, wrap) x[b,c,h,(w-1)%width]
        wp = (w - 1 + width) % width
        n_idx = ((b * channels + c) * height + h) * width + wp
        ngt = tl.load(x_ptr + n_idx, mask=mask, other=0)
        # band mask: active on (w%128)//16 in {0,2,4,6}
        band = ((w % 128) // 16) % 2
        result = tl.where(band == 0, cur ^ ngt, 0)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_banded_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
