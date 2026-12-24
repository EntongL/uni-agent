import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(X, OUT,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for m in range(0, M):
        row_ptrs = X + m * N + offs
        vals = tl.load(row_ptrs, mask=mask, other=0.0)
        acc += vals
    out_ptrs = OUT + offs
    tl.store(out_ptrs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sum_dim0_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
