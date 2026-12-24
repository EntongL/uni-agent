import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tan(x):
    return tl.sin(x) / tl.cos(x)


@triton.jit
def _repeat_interleave_tan_kernel(
    X, Y,
    n_out,
    od_post,   # Od * post
    post,      # prod of output sizes below dim
    sd,        # input size along dim
    r,         # repeat factor
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)

    # o is the flat output index
    pi = offs // od_post                      # pre-index (rows above dim)
    pd = (offs // post) % (od_post // r)      # position within dim in OUTPUT space
    qi = offs % post                          # post-index
    jd = pd // r                              # input position along dim
    in_idx = pi * (sd * post) + jd * post + qi

    xval = tl.load(X + in_idx)
    yval = _tan(xval)
    tl.store(Y + offs, yval)


@triton.jit
def _repeat_interleave_tan_loop_kernel(
    X, Y,
    n_out,
    od_post,   # Od * post
    post,
    sd,
    r,
    BLOCK_SIZE: tl.constexpr,
):
    # fixed grid of 256 programs; each loops tiles across the output
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    tile0 = pid * BLOCK_SIZE
    for start in range(tile0, n_out, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_out

        pi = offs // od_post
        pd = (offs // post) % (od_post // r)
        qi = offs % post
        jd = pd // r
        in_idx = pi * (sd * post) + jd * post + qi

        xval = tl.load(X + in_idx, mask=mask)
        yval = _tan(xval)
        tl.store(Y + offs, yval, mask=mask)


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

        # output shape
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        prod = 1
        for v in out_shape:
            prod *= int(v)
        n_out = prod

        # post = prod of sizes below dim (output == input there)
        post = 1
        for i in range(dim + 1, ndim):
            post *= int(shape[i])
        sd = int(shape[dim])
        od_post = (sd * r) * post

        y = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        xflat = x.reshape(-1)
        yflat = y.reshape(-1)

        BLOCK_SIZE = 1024
        if n_out <= 65536:
            grid = (triton.cdiv(n_out, BLOCK_SIZE),)
            _repeat_interleave_tan_kernel[grid](
                xflat, yflat,
                n_out, od_post, post, sd, r,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _repeat_interleave_tan_loop_kernel[(256,)](
                xflat, yflat,
                n_out, od_post, post, sd, r,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return y
