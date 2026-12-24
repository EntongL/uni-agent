import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr,
    out_ptr,
    n,
):
    pid = tl.program_id(0)
    i = pid // n
    j = pid % n

    a = tl.load(x_ptr + i)
    b = tl.load(x_ptr + j)

    base = pid * 2
    tl.store(out_ptr + base, tl.math.tanh(a))
    tl.store(out_ptr + base + 1, tl.math.tanh(b))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * n, 2), device=x.device, dtype=x.dtype)
        _meshgrid_stack_tanh_kernel[(n * n,)](
            x,
            out,
            n,
        )
        return out
