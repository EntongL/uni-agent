import torch
import triton
import triton.language as tl


@triton.jit
def _square_diag_kernel(x, out, n):
    # Each program computes one diagonal element: out[i] = x[i, i] ** 2
    i = tl.program_id(0)
    x_val = tl.load(x + i * n + i)
    tl.store(out + i, x_val * x_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        _square_diag_kernel[(n,)](x, out, n)
        return out
