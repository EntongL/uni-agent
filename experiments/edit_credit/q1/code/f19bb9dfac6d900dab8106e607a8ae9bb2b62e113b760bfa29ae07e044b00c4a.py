import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, repeat_values, dim, total_in, total_out,
                                  BLOCK: tl.constexpr):
    # x is 1D of size total_in; output is 1D of size total_out
    # repeat_interleave along dim 0 with scalar repeat_values
    pid = tl.program_id(0)
    # Each program handles BLOCK output elements
    out_offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_offsets < total_out
    # For repeat_interleave with scalar r along dim 0:
    # out[i] = x[i // r]
    src_idx = out_offsets // repeat_values
    src_idx = tl.minimum(src_idx, total_in - 1)  # safety clamp
    vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    result = tl.math.tan(vals)
    tl.store(out_ptr + out_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        repeat_values = self.repeat_interleave_values
        dim = self.repeat_interleave_dim
        # For 1D input with dim=0
        total_in = x.shape[0]
        total_out = total_in * repeat_values
        out = torch.empty((total_out,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(total_out, BLOCK),)
        _repeat_interleave_tan_kernel[grid](
            x, out, repeat_values, dim, total_in, total_out,
            BLOCK=BLOCK,
        )
        return out
