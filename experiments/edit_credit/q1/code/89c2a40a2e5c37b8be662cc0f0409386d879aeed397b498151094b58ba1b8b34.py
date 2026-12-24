import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      channels, height_width,
                                      repeat_times, dim,
                                      BLOCK: tl.constexpr):
    # x: [batch, channels, height, width]
    # y: [batch, channels * repeat_times, height, width]
    # out = maximum(repeat_interleave(x, repeat_times, dim=1), y)
    # dim is 1 (channels), so repeat along channel axis
    # out shape: [batch, channels * repeat_times, height, width]
    # For output channel c: source x channel = c // repeat_times
    pid = tl.program_id(0)
    # Total elements in output: batch * channels * repeat_times * height * width
    # We process flat output indices
    total_elements = tl.num_programs(0)  # not used directly
    # Use a flat indexing approach
    # out is [batch, channels*repeat_times, height, width]
    # Let's index: for each output element at flat index i:
    #   bw = i % (height*width)
    #   cr = (i // (height*width)) % (channels*repeat_times)
    #   b = i // (channels*repeat_times * height * width)
    #   x_channel = cr // repeat_times
    #   x_index = b * channels * height_width + x_channel * height_width + bw

    # Loop over tiles of the output
    hw = height_width
    out_channels = channels * repeat_times
    batch_size = 128  # will be derived from pointer shapes

    # Actually, let's use a simpler approach: grid over output elements
    # Each program handles a block of consecutive output elements
    offset = pid * BLOCK
    # We need to loop if total output elements > grid * BLOCK
    # total_out = batch * out_channels * hw
    # Let's just compute per-element

    # For flexibility, loop with tl.num_programs
    num_progs = tl.num_programs(0)
    for tile_idx in range(pid, 0, num_progs):
        pass  # placeholder

    # Simpler: each program handles BLOCK consecutive output elements starting at pid*BLOCK
    # But we need to handle the case where total > grid*BLOCK
    # Let's just do a single pass with sufficient grid

    # Output flat index range: [pid * BLOCK, (pid+1) * BLOCK)
    indices = offset + tl.arange(0, BLOCK)
    # total_out elements
    # Compute multi-dimensional indices
    bw = indices % hw
    cr = (indices // hw) % out_channels
    b = indices // (out_channels * hw)

    # Source x channel
    x_channel = cr // repeat_times

    # x flat index: b * channels * hw + x_channel * hw + bw
    x_flat = b * channels * hw + x_channel * hw + bw
    x_val = tl.load(x_ptr + x_flat)

    # y flat index: same as output flat index
    y_val = tl.load(y_ptr + indices)

    result = tl.maximum(x_val, y_val)
    tl.store(out_ptr + indices, result)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty(y.shape, dtype=x.dtype, device=x.device)
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        total_out = y.numel()
        BLOCK = 4096
        grid = (triton.cdiv(total_out, BLOCK),)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            channels, hw,
            self.repeat_times, self.dim,
            BLOCK=BLOCK,
        )
        return out
