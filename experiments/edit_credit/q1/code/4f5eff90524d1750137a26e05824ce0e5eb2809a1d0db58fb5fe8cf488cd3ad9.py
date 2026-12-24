import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_logical_or_kernel(x, y, out,
                              I, J, K):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)
    x_val = tl.load(x + i * J + j)
    y_val = tl.load(y + i * K + k)
    prod = x_val * y_val
    result = (prod != 0) | (prod != 0)
    tl.store(out + (i * J + j) * K + k, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        I, J = x.shape
        K = y.shape[1]
        out = torch.empty((I, J, K), device=x.device, dtype=torch.bool)
        _einsum_logical_or_kernel[(I, J, K)](x, y, out, I, J, K)
        return out
