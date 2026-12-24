import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_kernel(X, P, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    isneg = (x == float("-inf")).to(tl.float32)
    tl.store(P + offs, isneg, mask=mask)


@triton.jit
def diag_kernel(P, Out, N):
    row = tl.program_id(0)
    pval = tl.load(P + row * N + row)
    tl.store(Out + row, pval)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        total = M * N
        p = torch.empty((total,), dtype=torch.float32, device=x.device)
        out = torch.empty((K,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        isneginf_kernel[(triton.cdiv(total, BLOCK_SIZE),)](x, p, total, BLOCK_SIZE=BLOCK_SIZE)
        diag_kernel[(K,)](p, out, N)
        return out
