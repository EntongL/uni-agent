import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_kernel(X, P, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    isneg = (x == float("-inf")).to(tl.float32)
    tl.store(P + offs, isneg, mask=mask)


@triton.jit
def diag_kernel(P, Out, M, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    pval = tl.load(P + row * N + row, mask=(offs == row) & (offs < K))
    tl.store(Out + row, pval, mask=(offs == row) & (offs < K))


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
        diag_kernel[(K,)](p, out, M, N, K, BLOCK_SIZE=1)
        return out
