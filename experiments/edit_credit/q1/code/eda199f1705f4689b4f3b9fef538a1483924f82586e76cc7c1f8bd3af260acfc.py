import torch
import triton
import triton.language as tl


@triton.jit
def _sum_clone_kernel(X, Y, M, N, IS_DIM0: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if IS_DIM0:
        # sum over M (rows), output over N (cols). offs indexes cols.
        mask = offs < N
        acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
        for m in range(0, M):
            x = tl.load(X + m * N + offs, mask=mask)
            acc += x
        out = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty) + acc
        tl.store(Y + offs, out, mask=mask)
    else:
        # sum over N (cols), output over M (rows). offs indexes rows.
        mask = offs < M
        acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
        for n in range(0, N):
            x = tl.load(X + offs * N + n, mask=mask)
            acc += x
        out = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty) + acc
        tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = input_shape

    def forward(self, x):
        if x.dim() != 2 or self.dim not in (0, 1):
            return torch.clone(torch.sum(x, dim=self.dim))

        M, N = x.shape
        is_dim0 = self.dim == 0
        out_len = N if is_dim0 else M
        out = torch.empty((out_len,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(out_len, BLOCK_SIZE),)
        _sum_clone_kernel[grid](x, out, M, N, IS_DIM0=is_dim0, BLOCK_SIZE=BLOCK_SIZE)
        return out
