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
    # Input x: (batch, channels, height, width)
    # Output: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h+1) % height, w]
    pid = tl.program_id(0)
    total_bhw = batch_size * height * width
    for base in range(pid, total_bhw, tl.num_programs(0)):
        b = base // (height * width)
        rem = base % (height * width)
        h = rem // width
        w = rem % width
        h_next = (h + 1) % height
        c_idx = tl.arange(0, BLOCK)
        c_mask = c_idx < channels
        # x[b, c, h, w]
        x_offset = ((b * channels + c_idx) * height + h) * width + w
        x_val = tl.load(x_ptr + x_offset, mask=c_mask, other=0)
        # x[b, c, (h+1)%height, w]
        x_next_offset = ((b * channels + c_idx) * height + h_next) * width + w
        x_next = tl.load(x_ptr + x_next_offset, mask=c_mask, other=0)
        result = x_val ^ x_next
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
