import torch
import triton
import triton.language as tl


@triton.jit
def _flip_amax_kernel(x_ptr, out_ptr, M, N,
                       flip_m: tl.constexpr, flip_n: tl.constexpr,
                       amax_m: tl.constexpr, amax_n: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    if flip_m:
        src_m = M - 1 - offs_m
    else:
        src_m = offs_m
    if flip_n:
        src_n = N - 1 - offs_n
    else:
        src_n = offs_n

    x = tl.load(x_ptr + src_m[:, None] * N + src_n[None, :], mask=mask, other=float('-inf'))

    if amax_m and amax_n:
        result = tl.max(x)
        out = tl.full([BLOCK_M, BLOCK_N], result, dtype=x.dtype)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)
    elif amax_m:
        result = tl.max(x, axis=0)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
                 tl.broadcast_to(result[None, :], [BLOCK_M, BLOCK_N]), mask=mask)
    else:
        result = tl.max(x, axis=1)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
                 tl.broadcast_to(result[:, None], [BLOCK_M, BLOCK_N]), mask=mask)


def _as_tuple(dims):
    if isinstance(dims, (tuple, list)):
        return tuple(dims)
    return (dims,)


class ModelNew(torch.nn.Module):
    def __init__(self, dims_flip, dims_amax):
        super(ModelNew, self).__init__()
        self.dims_flip = _as_tuple(dims_flip)
        self.dims_amax = _as_tuple(dims_amax)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        flip_m = 0 in self.dims_flip
        flip_n = 1 in self.dims_flip
        amax_m = 0 in self.dims_amax
        amax_n = 1 in self.dims_amax
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _flip_amax_kernel[grid](
            x, out, M, N,
            flip_m=flip_m, flip_n=flip_n,
            amax_m=amax_m, amax_n=amax_n,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
