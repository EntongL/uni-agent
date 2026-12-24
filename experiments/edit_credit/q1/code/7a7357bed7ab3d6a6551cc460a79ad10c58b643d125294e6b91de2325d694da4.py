import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # x shape: (batch, channels, height, width)
    # out shape: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    pid = tl.program_id(0)
    total = batch_size * height * width
    for base in range(0, total, tl.num_programs(0)):
        bhw = base + pid
        if bhw < total:
            b = bhw // (height * width)
            rem = bhw % (height * width)
            h = rem // width
            w = rem % width
            for c in tl.static_range(channels):
                cur = tl.load(x_ptr + (b * channels + c) * height * width + h * width + w)
                nxt = tl.load(x_ptr + (b * channels + ((c + 1) % channels)) * height * width + h * width + w)
                tl.store(out_ptr + (b * height + h) * width * channels + w * channels + c,
                         cur ^ nxt)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out, batch_size, channels, height, width,
            BLOCK=1,
        )
        return out
