import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(
    x_ptr,
    out_ptr,
    n_elem,          # x.numel()
    total_out,       # output.numel()
    r,               # repeat_interleave_values
    d,               # repeat_interleave_dim
    dim_size,        # x.shape[dim]
    stride_in,       # product of sizes after dim in x
    stride_out,      # product of sizes after dim in output
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < total_out
    src = off // r
    j = src // stride_in
    in_flat = j * stride_in + (src - j * stride_in)
    val = tl.load(x_ptr + in_flat, mask=mask)
    s = tl.sin(val)
    c = tl.cos(val)
    res = s / c
    tl.store(out_ptr + off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 0:
            d = 0
        else:
            d = d % ndim
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[d] = shape[d] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        dim_size = shape[d]
        stride_in = 1
        for k in range(d + 1, ndim):
            stride_in *= shape[k]
        stride_out = 1
        for k in range(d + 1, ndim):
            stride_out *= out_shape[k]
        total_out = out.numel()
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](
            x, out, n_elem, total_out, r, d, dim_size,
            stride_in, stride_out, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
