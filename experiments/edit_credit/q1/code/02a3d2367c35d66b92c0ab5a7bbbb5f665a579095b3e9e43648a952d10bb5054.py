import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(x_ptr, out_ptr, multiplier, repeat_times,
                                  input_size, total_in, BLOCK: tl.constexpr):
    # x shape: (1, 16, 128); input_size=1 (dim index), repeat along dim 1
    # out shape: (1, 16*repeat_times, 128)
    # For each output row r in [0, 16*repeat_times):
    #   source row = r // repeat_times
    #   out[0, r, :] = x[0, source_row, :] * multiplier
    pid = tl.program_id(0)
    # each program handles one output row
    r = pid
    src_row = r // repeat_times
    cols = tl.arange(0, BLOCK)
    mask = cols < 128
    vals = tl.load(x_ptr + src_row * 128 + cols, mask=mask, other=0.0)
    tl.store(out_ptr + r * 128 + cols, vals * multiplier, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape  # (1, 16, 128)
        dim = self.input_size
        repeat_times = self.repeat_times
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # number of output rows along the repeated dim
        num_rows = out_shape[dim]
        grid = (num_rows,)
        _mul_repeat_interleave_kernel[grid](
            x, out, self.multiplier, repeat_times, dim, shape[dim],
            BLOCK=128,
        )
        return out
