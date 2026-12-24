import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_kernel(x_ptr, vals_ptr, out_ptr,
                   N, M, S, D, C,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # For each output index o along the repeated dim, find the source index s
    # such that cum[s-1] <= o < cum[s].  Scan source indices in order; the
    # first s whose cumulative count exceeds o is the answer.  Equivalent to
    # repeatedly subtracting counts from o until a count is larger than the
    # remaining remainder.
    s_idx = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    rem = offs  # remaining count to subtract from o
    for s in range(0, N):
        c = tl.load(vals_ptr + s)  # int32
        s_idx += (c > rem).to(tl.int32)
        rem -= tl.where(c > rem, rem, c)

    # output linear index -> input linear index
    out_linear = offs
    inp_linear = (out_linear // D) * S + (s_idx.to(tl.int32) * D) + (out_linear % D)

    x = tl.load(x_ptr + inp_linear, mask=mask)
    # tan(x) = sin(x) / cos(x); guard divide-by-zero where cos(x) == 0
    s = tl.sin(x)
    c = tl.cos(x)
    c_safe = tl.where(c == 0.0, 1e-30, c)
    y = s / c_safe
    tl.store(out_ptr + out_linear, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        vals = self.repeat_interleave_values
        dim = self.repeat_interleave_dim
        if isinstance(vals, torch.Tensor):
            vals_list = vals.detach().to(torch.int32).cpu().tolist()
            if isinstance(vals_list, int):
                vals_list = [vals_list]
        else:
            vals_list = [vals] if isinstance(vals, int) else list(vals)
        M = int(sum(vals_list))

        ndim = x.dim()
        shape = list(x.shape)
        D = shape[dim]
        S = int(torch.prod(torch.tensor(shape[:dim], dtype=torch.int64))) if dim > 0 else 1
        C = int(torch.prod(torch.tensor(shape[dim + 1:], dtype=torch.int64))) if dim < ndim - 1 else 1

        N = len(vals_list)
        if N == 0:
            return x.new_zeros(list(shape[:dim]) + [0] + list(shape[dim + 1:]))

        out_shape = list(shape[:dim]) + [M] + list(shape[dim + 1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        Mtotal = int(out.numel())
        if Mtotal == 0:
            return out

        vals_dev = vals if isinstance(vals, torch.Tensor) else torch.tensor(
            vals_list, dtype=torch.int32, device=x.device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(Mtotal, BLOCK_SIZE),)
        _ri_tan_kernel[grid](
            x, vals_dev, out,
            N, M, S, D, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
