import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + offs * (N + 1) + offs
    vals = tl.load(ptr, mask=mask)
    isneginf = vals == float("-inf")
    tl.store(Y + offs, isneginf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        y = torch.empty((N,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _isneginf_diag_kernel[(N,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
