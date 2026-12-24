import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, Out, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs * (M + 1), mask=mask)
    isneg = (x == float("-inf")).to(tl.int8)
    tl.store(Out + offs, isneg, mask=mask)


def isneginf_diag(x, M):
    out = torch.empty(M, device=x.device, dtype=torch.int8)
    BLOCK_SIZE = 128
    grid = (triton.cdiv(M, BLOCK_SIZE),)
    isneginf_diag_kernel[grid](x, out, M, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(
            torch.tensor(torch.full(tensor_shape, float("-inf")))
        )
        self.M = tensor_shape[0]

    def forward(self, x):
        M = x.shape[0]
        return isneginf_diag(x, M)
