import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_layernorm_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, repeat_times,
    weight_ptr, bias_ptr, eps,
    BLOCK_IN: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    cols = tl.arange(0, BLOCK_IN)
    mask = cols < input_dim
    x = tl.load(x_ptr + row * input_dim + cols, mask=mask, other=0.0)
    # repeat_interleave along dim=1: each input col repeated repeat_times times
    # output col = in_col * repeat_times + r
    # normalized over the full output row (input_dim * repeat_times)
    # mean/var over all output elements = mean/var over input elements
    # (each input element appears repeat_times times)
    mean = tl.sum(x, axis=0) / input_dim
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / input_dim
    rstd = tl.math.rsqrt(var + eps)
    normed = diff * rstd
    # write out: for each input col, repeat_times consecutive output cols
    for r in tl.range(0, repeat_times):
        out_cols = cols * repeat_times + r
        w = tl.load(weight_ptr + out_cols, mask=mask, other=1.0)
        b = tl.load(bias_ptr + out_cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * (input_dim * repeat_times) + out_cols,
                 normed * w + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_dim, repeat_times, normalized_shape, eps):
        super().__init__()
        self.repeat_dim = repeat_dim
        self.repeat_times = repeat_times
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = x.contiguous()
        batch_size, input_dim = x.shape
        out = torch.empty((batch_size, input_dim * self.repeat_times),
                          device=x.device, dtype=x.dtype)
        BLOCK_IN = triton.next_power_of_2(input_dim)
        grid = (batch_size,)
        _repeat_interleave_layernorm_kernel[grid](
            x, out,
            batch_size, input_dim, self.repeat_times,
            self.weight, self.bias, self.eps,
            BLOCK_IN=BLOCK_IN,
        )
        return out
