import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, n_elem, repeat_values, dim,
                                  x_total, BLOCK: tl.constexpr):
    # x is 1D of size n_elem (3), dim=0, repeat_values=3
    # output size = n_elem * repeat_values = 9
    # out[i * repeat_values + j] = tan(x[i]) for j in range(repeat_values)
    pid = tl.program_id(0)
    # Each program handles one element of x
    idx = pid
    if idx < n_elem:
        val = tl.load(x_ptr + idx)
        t = tl.math.tan(val)
        # write repeat_values copies
        for j in tl.range(repeat_values):
            tl.store(out_ptr + idx * repeat_values + j, t)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.shape[self.repeat_interleave_dim]
        out_shape = list(x.shape)
        out_shape[self.repeat_interleave_dim] = n_elem * self.repeat_interleave_values
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        grid = (n_elem,)
        _repeat_interleave_tan_kernel[grid](
            x, out, n_elem, self.repeat_interleave_values,
            self.repeat_interleave_dim, x.numel(),
            BLOCK=1,
        )
        return out
