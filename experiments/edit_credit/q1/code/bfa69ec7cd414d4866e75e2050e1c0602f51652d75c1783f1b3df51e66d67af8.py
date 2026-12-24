import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, width, W: tl.constexpr, WPER: tl.constexpr, H: tl.constexpr):
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1) % channels, h, w]
    # x is contiguous (b, c, h, w); out is contiguous (b, h, w, c)
    # Grid is over batches (<= 256); loop over (h, w0) tiles with num_programs.
    b = tl.program_id(0)
    num_prog = tl.num_programs(0)
    num_w = width // W
    for tile in range(b, H * num_w, num_prog):
        h = tile // num_w
        w0 = (tile % num_w) * W
        w = w0 + tl.arange(0, W)
        out_base = b * H * width * channels + h * width * channels
        x_base = (b * channels) * H * width + h * width
        for c in tl.range(0, channels):
            c2 = (c + 1) % channels
            val = tl.load(x_ptr + x_base + c * H * width + w, mask=(w < width), other=0)
            val2 = tl.load(x_ptr + x_base + c2 * H * width + w, mask=(w < width), other=0)
            tl.store(out_ptr + out_base + w * channels + c, val ^ val2, mask=(w < width))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (batch,)
        _permute_xor_kernel[grid](
            x, out, channels, width,
            W=256, WPER=1, H=height,
        )
        return out
