import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, M, N, diagonal, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    row = offs // N
    col = offs % N
    keep = (col - row <= diagonal) & mask
    x = tl.load(x_ptr + offs, mask=keep, other=0)
    # logical_not then tril: below the diagonal keep the negated value,
    # above the diagonal the result is False (0).
    val = (x == 0) & keep
    tl.store(out_ptr + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
