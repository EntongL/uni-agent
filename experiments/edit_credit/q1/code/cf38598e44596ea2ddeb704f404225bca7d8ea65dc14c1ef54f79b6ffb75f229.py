import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # out has N//2 columns; one program handles BLOCK_SIZE output columns.
    pid_out = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs = pid_out * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N // 2)

    # gather the two input elements averaged into each output slot
    src = pid_b * N + offs * 2
    x0 = tl.load(x_ptr + src, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + src + 1, mask=mask, other=0.0)

    def mish(v):
        softplus = tl.log(1.0 + tl.exp(v))
        return v * tl.math.tanh(softplus)

    a = mish(x0)
    b = mish(x1)
    avg = (a + b) * 0.5

    dst = pid_b * (N // 2) + offs
    tl.store(out_ptr + dst, avg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, N // 2), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(N // 2, BLOCK_SIZE), B)
        _mish_avgpool1d_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
