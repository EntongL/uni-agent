import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    """Sum a 2D tensor over dim 0 (rows). Output shape (N,).
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N)).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    s = tl.sum(x, axis=0)
    optr = out_ptr + offs_n
    tl.store(optr, s, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sum_dim0_kernel[grid](x, out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
