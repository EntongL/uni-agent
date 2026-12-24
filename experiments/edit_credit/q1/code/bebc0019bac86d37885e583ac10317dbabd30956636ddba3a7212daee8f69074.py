import math
import torch
import triton
import triton.language as tl


@triton.jit
def _any_cos_kernel(x_ptr, out_ptr,
                    M, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is a 2D contiguous tensor of shape (M, N).
    # out[i] = cos( any( x[i, :], dim=1 ) )
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask = mask_m[:, None] & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    nonzero = (x != 0.0)
    anyb = tl.max(tl.where(nonzero, 1, 0), axis=1)
    res = tl.cos(anyb.to(tl.float32))
    tl.store(out_ptr + offs_m, res, mask=mask_m)


def _next_pow2(v):
    v = max(1, int(v))
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        ndim = x.dim()
        dim = self.input_size % ndim
        reduced = x.shape[dim]
        outer = math.prod(x.shape) // reduced

        # output shape = original shape without the reduced dim
        out_shape = x.shape[:dim] + x.shape[dim + 1:]

        # contiguous block reduction: reduced axis is the innermost axis
        x2d = x.reshape(outer, reduced)
        M = outer
        N = reduced

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if M == 0 or N == 0:
            return out

        BLOCK_M = 32
        BLOCK_N = _next_pow2(N)
        if BLOCK_N > 4096:
            BLOCK_N = 4096

        grid = (triton.cdiv(M, BLOCK_M),)
        _any_cos_kernel[grid](x2d, out, M, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
