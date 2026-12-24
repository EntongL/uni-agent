import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, M, N, diag, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs % N
    mask = offs < M * N
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    notx = x == 0  # logical_not of the boolean input
    keep = col <= (row + diag)  # tril with diagonal=diag
    val = tl.where(keep, notx, 0).to(tl.int8)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim, BLOCK_SIZE)
        return out
