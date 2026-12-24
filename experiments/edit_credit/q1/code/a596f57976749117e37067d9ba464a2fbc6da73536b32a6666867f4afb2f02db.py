import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    nmask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for m0 in range(0, M, BLOCK_M):
        mm = m0 + offs_m
        ptrs = X + mm[:, None] * N + offs_n[None, :]
        x = tl.load(ptrs, mask=(mm[:, None] < M) & (nmask[None, :]), other=0.0)
        acc += tl.sum(x, axis=0)
    tl.store(OUT + offs_n, acc, mask=nmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.shape = tuple(input_shape)

    def forward(self, x):
        out = torch.empty(x.shape[self.dim + 1:], dtype=x.dtype, device=x.device)
        if self.dim == 0:
            M = x.shape[0]
            N = x.shape[1]
            BLOCK_N = 128
            BLOCK_M = 64
            grid = (triton.cdiv(N, BLOCK_N),)
            _sum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            out = torch.sum(x, dim=self.dim)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
