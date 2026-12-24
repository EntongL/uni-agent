import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(
    x_ptr, out_ptr,
    N, M,
    BLOCK: tl.constexpr,
):
    # Reference computes:
    #   y = torch.stack([torch.expm1(xi) for xi in x])   # x: (N, M) -> y: (N, M)
    # So y[n, m] = expm1(x[n, m]) for every element.  We flatten both the
    # contiguous (N, M) input and the contiguous (N, M) output and apply
    # expm1 elementwise.  One program per tile of the flattened tensor.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * M
    mask = offs < total

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # expm1(x) = exp(x) - 1
    v = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        total = N * M
        if total == 0:
            return out

        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _stack_expm1_kernel[grid](x, out, N, M, BLOCK=BLOCK)
        return out
