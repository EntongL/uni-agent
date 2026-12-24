import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    x = tl.load(X + offs * C + offs, mask=mask)
    isneg = tl.where(x == float("-inf"), 1.0, 0.0)
    tl.store(OUT + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        R, C = x.shape
        R = min(R, C)
        out = torch.empty(R, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1
        while BLOCK_SIZE < R:
            BLOCK_SIZE *= 2
        isneginf_diag_kernel[(1,)](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
