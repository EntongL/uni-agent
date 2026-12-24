import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_mean_kernel(
    x_ptr, out_ptr,
    batch_size, input_size, repeat_times, mean_dim,
    BLOCK: tl.constexpr,
):
    # x: [batch_size, input_size]
    # repeat_interleave along dim=0 -> [batch_size*repeat_times, input_size]
    # then mean along mean_dim
    if mean_dim == 0:
        # mean over the repeated (first) dim -> result [input_size]
        col = tl.program_id(0)
        if col < input_size:
            acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
            count = 0
            for i in range(0, batch_size * repeat_times, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < batch_size * repeat_times
                vals = tl.load(x_ptr + (offs // repeat_times) * input_size + col,
                               mask=mask, other=0)
                acc += vals
                count += tl.sum(mask.to(x_ptr.dtype.element_ty))
            out_ptr + col = acc / count
    else:
        # mean over input_size dim -> result [batch_size*repeat_times]
        row = tl.program_id(0)
        if row < batch_size * repeat_times:
            src_row = row // repeat_times
            offs = tl.arange(0, BLOCK)
            mask = offs < input_size
            vals = tl.load(x_ptr + src_row * input_size + offs, mask=mask, other=0)
            out_ptr + row = tl.sum(vals) / input_size


class ModelNew(nn.Module):
    def __init__(self, repeat_times, mean_dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        input_size = x.shape[1]
        if self.mean_dim == 0:
            out = torch.empty((input_size,), device=x.device, dtype=x.dtype)
            grid = (input_size,)
            _repeat_interleave_mean_kernel[grid](
                x, out, batch_size, input_size, self.repeat_times, self.mean_dim,
                BLOCK=256,
            )
        else:
            out = torch.empty((batch_size * self.repeat_times,), device=x.device, dtype=x.dtype)
            grid = (batch_size * self.repeat_times,)
            _repeat_interleave_mean_kernel[grid](
                x, out, batch_size, input_size, self.repeat_times, self.mean_dim,
                BLOCK=256,
            )
        return out
