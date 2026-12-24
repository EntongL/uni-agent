import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs * (N + 1), mask=offs < N, other=float("inf"))
    res = (x == float("-inf")).to(tl.float32)
    tl.store(out_ptr + offs, res, mask=offs < N)


def _isneginf_diag(x):
    N = x.shape[0]
    out = torch.empty((N,), device=x.device, dtype=torch.float32)
    BLOCK_SIZE = max(16, triton.next_power_of_2(N))
    isneginf_diag_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(
            torch.tensor(torch.full(tensor_shape, float("-inf")))
        )

    def forward(self, x):
        return _isneginf_diag(x)
