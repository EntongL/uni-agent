import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = batch_size * channels * height * width
    # output shape: (batch, height, width, channels)
    # out index o -> b, h, w, c
    # input x shape: (batch, channels, height, width)
    # value at out[b,h,w,c] = x[b,c,h,w] ^ x[b,c',h,w] where c' = (c-1) mod channels
    for base in range(pid * BLOCK, total, BLOCK * tl.num_programs(0)):
        o = base + tl.arange(0, BLOCK)
        mask = o < total
        c = o % channels
        w = (o // channels) % width
        h = (o // (channels * width)) % height
        b = o // (channels * width * height)
        in_off = ((b * channels + c) * height + h) * width + w
        prev_c = tl.where(c == 0, channels - 1, c - 1)
        prev_off = ((b * channels + prev_c) * height + h) * width + w
        val = tl.load(x_ptr + in_off, mask=mask, other=0)
        prev = tl.load(x_ptr + prev_off, mask=mask, other=0)
        tl.store(out_ptr + o, val ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        total = batch_size * channels * height * width
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
