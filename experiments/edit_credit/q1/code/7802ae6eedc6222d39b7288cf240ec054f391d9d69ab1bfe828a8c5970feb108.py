import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr, out_ptr,
    total_bhw, input_size, height, width,
    BLOCK: tl.constexpr,
):
    # x has shape [batch, input_size, height, width]
    # std computed over dim=1 (input_size)
    # x[b, i, h, w] is at flat index ((b * input_size + i) * height + h) * width + w
    # For a given (b, h, w), the input_size values are at:
    #   ((b * input_size + i) * height + h) * width + w  for i in [0, input_size)
    # These are separated by height * width in memory.
    num_prog = tl.num_programs(0)
    prog_id = tl.program_id(0)
    hw = height * width
    n_minus_1 = input_size - 1
    for idx in range(prog_id, total_bhw, num_prog):
        w = idx % width
        h = (idx // width) % height
        b = idx // hw
        # load the input_size values for this (b, h, w)
        total = 0.0
        sq_sum = 0.0
        for i in tl.range(input_size):
            flat_idx = ((b * input_size + i) * height + h) * width + w
            v = tl.load(x_ptr + flat_idx)
            total += v
            sq_sum += v * v
        mean = total / input_size
        var = (sq_sum - input_size * mean * mean) / n_minus_1
        std = tl.sqrt(var)
        # store result
        for i in tl.range(input_size):
            flat_idx = ((b * input_size + i) * height + h) * width + w
            val = tl.load(x_ptr + flat_idx)
            tl.store(out_ptr + flat_idx, std + std * val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        total_bhw = batch * height * width
        input_size = self.input_size
        grid = (256,)
        _std_addcmul_kernel[grid](
            x, out, total_bhw, input_size, height, width,
            BLOCK=32,
        )
        return out
