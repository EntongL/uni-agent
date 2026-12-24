import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, repeat_values, x_len, out_len):
    # Each program handles one output element
    idx = tl.program_id(0)
    if idx >= out_len:
        return
    # Find which input element maps to this output index
    # repeat_interleave with repeat_values on dim 0:
    # output[0:repeat_values] = x[0] repeated
    # output[repeat_values:2*repeat_values] = x[1] repeated
    # etc.
    # For uniform repeat_values, input_idx = idx // repeat_values
    input_idx = idx // repeat_values
    val = tl.load(x_ptr + input_idx)
    result = tl.math.tan(val)
    tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        repeat_values = self.repeat_interleave_values
        x_len = x.shape[self.repeat_interleave_dim]
        out_len = x_len * repeat_values
        # Total output elements
        total_out = x.numel() * repeat_values
        out = torch.empty((out_len,), dtype=x.dtype, device=x.device)
        grid = (total_out,)
        _repeat_interleave_tan_kernel[grid](
            x, out, repeat_values, x_len, total_out,
            num_warps=1,
        )
        return out
