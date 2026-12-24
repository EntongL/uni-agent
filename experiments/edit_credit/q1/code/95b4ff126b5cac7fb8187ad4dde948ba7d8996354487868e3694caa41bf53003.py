import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs * N + offs, mask=mask)
    neginf = x == float("-inf")
    tl.store(OUT + offs, neginf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        _isneginf_diag_kernel[(1,)](x, out, M, N, BLOCK_SIZE=triton.next_power_of_2(M))
        return out
