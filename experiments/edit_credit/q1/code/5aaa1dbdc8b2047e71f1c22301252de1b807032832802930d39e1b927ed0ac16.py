import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // n
    col = pid % n

    idx = tl.arange(0, BLOCK)
    mask = idx < n

    a = tl.load(x_ptr + idx, mask=mask, other=0.0)
    b = tl.load(x_ptr + idx, mask=mask, other=0.0)

    base = (row * n + col) * n
    tl.store(out_ptr + base + idx, tl.math.tanh(a), mask=mask)
    tl.store(out_ptr + base + idx + n, tl.math.tanh(b), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * n, 2 * n), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _meshgrid_stack_tanh_kernel[(n * n,)](
            x,
            out,
            n,
            BLOCK=BLOCK,
        )
        return out
