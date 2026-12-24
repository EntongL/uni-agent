import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    input_size, repeat_times, multiplier,
    total_in,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one input element index.
    # total_in = number of elements in x (flattened)
    idx = pid
    if idx >= total_in:
        return
    val = tl.load(x_ptr + idx) * multiplier
    # output position: for input element idx, it is repeated repeat_times times
    # starting at idx * repeat_times
    out_start = idx * repeat_times
    for r in range(repeat_times):
        tl.store(out_ptr + out_start + r, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        total_in = x.numel()
        out_shape = list(x.shape)
        out_shape[self.input_size] = out_shape[self.input_size] * self.repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        grid = (total_in,)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            self.input_size, self.repeat_times, self.multiplier,
            total_in,
            BLOCK=1,
        )
        return out
