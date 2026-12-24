import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    height,
    width,
    BLOCK: tl.constexpr,
):
    # x: [batch, channels, height, width] uint8
    # out: [batch, height, width, channels]
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // width
    w = hw % width

    # load the channel values for this (b, h, w)
    # x[b, c, h, w] is at offset b*channels*height*width + c*height*width + h*width + w
    base = b * channels * height * width + h * width + w
    c = tl.arange(0, BLOCK)
    c_mask = c < channels
    vals = tl.load(x_ptr + base + c * height * width, mask=c_mask, other=0)
    # rolled by 1 along channel dim: x[b, (c+1)%channels, h, w]
    rc = (c + 1) % channels
    rolled = tl.load(x_ptr + base + rc * height * width, mask=c_mask, other=0)
    result = tl.where(c_mask, vals ^ rolled, 0)

    # out[b, h, w, c] at offset b*height*width*channels + (h*width + w)*channels + c
    out_base = b * height * width * channels + hw * channels
    tl.store(out_ptr + out_base + c, result, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (batch_size, height * width)
        _permute_xor_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            height,
            width,
            BLOCK=4,
        )
        return out
