import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    isneg = (x == float("-inf")).to(tl.float32)
    val = tl.sum(tl.where(offs == row, isneg, 0.0))
    tl.store(Out + row, val)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        out = torch.empty((K,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        isneginf_diag_kernel[(K,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
