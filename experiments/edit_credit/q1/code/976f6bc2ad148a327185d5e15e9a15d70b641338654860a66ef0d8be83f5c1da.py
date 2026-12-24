import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, repeat):
    idx = tl.program_id(0)
    input_idx = idx // repeat
    val = tl.load(x_ptr + input_idx)
    # tan(x) = sin(x) / cos(x)
    result = tl.sin(val) / tl.cos(val)
    tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        input_len = x.shape[self.repeat_interleave_dim]
        output_len = input_len * self.repeat_interleave_values
        out = torch.empty((output_len,), dtype=x.dtype, device=x.device)
        grid = (output_len,)
        _repeat_interleave_tan_kernel[grid](
            x, out, self.repeat_interleave_values
        )
        return out
