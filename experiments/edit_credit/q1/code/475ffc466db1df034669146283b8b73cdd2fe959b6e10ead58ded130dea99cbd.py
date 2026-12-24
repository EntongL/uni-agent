import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tan(x):
    return tl.sin(x) / tl.cos(x)


@triton.jit
def _map_in_idx(o, od_post, post, od, sd, r):
    pi = o // od_post                  # pre flat index
    pd = (o // post) % od              # output position along dim (0..od-1)
    qi = o % post                      # post flat index
    jd = pd // r                       # input position along dim
    return pi * (sd * post) + jd * post + qi


@triton.jit
def _repeat_interleave_tan_kernel(
    X, Y,
    n_out,
    od_post,   # O_m * post
    post,
    od,        # output size along dim = sd * r
    sd,
    r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_idx = _map_in_idx(offs, od_post, post, od, sd, r)
    xval = tl.load(X + in_idx)
    tl.store(Y + offs, _tan(xval))


@triton.jit
def _repeat_interleave_tan_loop_kernel(
    X, Y,
    n_out,
    od_post,
    post,
    od,
    sd,
    r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile0 = pid * BLOCK_SIZE
    for start in range(tile0, n_out, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_out
        in_idx = _map_in_idx(offs, od_post, post, od, sd, r)
        xval = tl.load(X + in_idx, mask=mask)
        tl.store(Y + offs, _tan(xval), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        shape = list(x.shape)
        ndim = len(shape)

        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        prod = 1
        for v in out_shape:
            prod *= int(v)
        n_out = prod

        post = 1
        for i in range(dim + 1, ndim):
            post *= int(shape[i])
        sd = int(shape[dim])
        od = sd * r
        od_post = od * post

        y = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        xflat = x.reshape(-1)
        yflat = y.reshape(-1)

        BLOCK_SIZE = 1024
        if n_out <= 65536:
            grid = (triton.cdiv(n_out, BLOCK_SIZE),)
            _repeat_interleave_tan_kernel[grid](
                xflat, yflat, n_out, od_post, post, od, sd, r,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _repeat_interleave_tan_loop_kernel[(256,)](
                xflat, yflat, n_out, od_post, post, od, sd, r,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return y
