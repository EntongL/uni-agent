import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_uniform_kernel(x_ptr, out_ptr,
                           R, S, D, C,
                           BLOCK_SIZE: tl.constexpr):
    # scalar repeat_interleave: every element along dim repeated R times.
    # out layout [S, D*R, C].  o = si*(D*R)*C + di_out*C + ci
    # source dim index = di_out // R.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    M = S * D * R * C
    mask = offs < M

    out_linear = offs
    si = out_linear // (D * R * C)
    ci = out_linear % C
    di_out = (out_linear // C) % (D * R)
    s_idx = di_out // R
    inp_linear = si * (S * D * C) + s_idx * C + ci

    x = tl.load(x_ptr + inp_linear, mask=mask)
    s = tl.sin(x)
    c = tl.cos(x)
    c_safe = tl.where(c == 0.0, 1e-30, c)
    y = s / c_safe
    tl.store(out_ptr + out_linear, y, mask=mask)


@triton.jit
def _ri_tan_perindex_kernel(x_ptr, vals_ptr, out_ptr,
                            N, M, S, D, C,
                            BLOCK_SIZE: tl.constexpr):
    # per-index repeat values: vals[s] elements for source index s along dim.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # out layout [S, M, C].  o = si*M*C + do*C + ci.  find source s along dim.
    si = offs // (M * C)
    ci = offs % C
    do = (offs // C) % M

    s_idx = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    rem = do
    for s in range(0, N):
        c = tl.load(vals_ptr + s)  # int32
        s_idx += (c > rem).to(tl.int32)
        rem -= tl.where(c > rem, rem, c)

    inp_linear = si * (S * D * C) + s_idx.to(tl.int32) * C + ci

    x = tl.load(x_ptr + inp_linear, mask=mask)
    s = tl.sin(x)
    c = tl.cos(x)
    c_safe = tl.where(c == 0.0, 1e-30, c)
    y = s / c_safe
    tl.store(out_ptr + out_linear, y, mask=mask)


def _prod_int(vals):
    r = 1
    for v in vals:
        r = r * int(v)
    return r


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        vals = self.repeat_interleave_values
        dim = self.repeat_interleave_dim

        ndim = x.dim()
        shape = list(x.shape)
        D = int(shape[dim])
        S = _prod_int(shape[:dim])
        C = _prod_int(shape[dim + 1:])

        BLOCK_SIZE = 128
        is_tensor = isinstance(vals, torch.Tensor)

        if isinstance(vals, int) or (is_tensor and vals.dim() == 0 and vals.numel() == 1):
            R = int(vals.item()) if is_tensor else int(vals)
            M = D * R
            out_shape = list(shape[:dim]) + [M] + list(shape[dim + 1:])
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            Mtotal = S * M * C
            if Mtotal == 0:
                return out
            grid = (triton.cdiv(Mtotal, BLOCK_SIZE),)
            _ri_tan_uniform_kernel[grid](x, out, R, S, D, C, BLOCK_SIZE=BLOCK_SIZE)
            return out

        # per-index mode
        if is_tensor:
            vals_list = vals.detach().to(torch.int32).cpu().tolist()
            if isinstance(vals_list, int):
                vals_list = [vals_list]
        else:
            vals_list = [vals] if isinstance(vals, int) else list(vals)

        N = len(vals_list)
        if N == 0:
            return x.new_zeros(list(shape[:dim]) + [0] + list(shape[dim + 1:]))
        M = _prod_int(vals_list) if N == 1 else None
        if M is None:
            M = 0
            for v in vals_list:
                M = M + int(v)
        out_shape = list(shape[:dim]) + [M] + list(shape[dim + 1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        Mtotal = S * M * C
        if Mtotal == 0:
            return out
        vals_dev = vals if is_tensor else torch.tensor(
            vals_list, dtype=torch.int32, device=x.device)
        grid = (triton.cdiv(Mtotal, BLOCK_SIZE),)
        _ri_tan_perindex_kernel[grid](
            x, vals_dev, out, N, M, S, D, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
