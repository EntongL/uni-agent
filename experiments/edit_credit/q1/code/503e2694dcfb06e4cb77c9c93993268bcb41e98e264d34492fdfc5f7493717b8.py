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
    # Output layout: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1) % channels, h, w]
    pid = tl.program_id(0)
    # Each program handles a chunk of (b, h, w) elements
    total_bhw = batch_size * height * width
    # Linear index over (b, h, w)
    for base in range(pid, total_bhw, tl.num_programs(0)):
        b = base // (height * width)
        rem = base % (height * width)
        h = rem // width
        w = rem % width
        # Load x[b, :, h, w] for all channels (channels is small)
        c_idx = tl.arange(0, BLOCK)
        c_mask = c_idx < channels
        x_val = tl.load(x_ptr + ((b * channels + c_idx) * height + h) * width + w, mask=c_mask, other=0)
        # roll by 1 along channel dim: x[b, (c+1)%channels, h, w]
        rolled = tl.load(x_ptr + ((b * channels + (c_idx + 1) % channels) * height + h) * width + w, mask=c_mask, other=0)
        result = x_val ^ rolled
        # Store to out[b, h, w, c]
        out_offset = ((b * height + h) * width + w) * channels + c_idx
        tl.store(out_ptr + out_offset, result, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (256,)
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
