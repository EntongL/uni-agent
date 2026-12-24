import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < M
    x = tl.load(X + offs * N + offs, mask=valid)
    isneg = x == float("-inf")
    tl.store(OUT + offs, isneg, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.M = tensor_shape[0]

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        isneginf_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
