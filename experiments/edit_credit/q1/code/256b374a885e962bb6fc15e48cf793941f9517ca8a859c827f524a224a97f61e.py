import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    # numerically-stable softplus(x) = max(x,0) + log1p(exp(-|x|))
    return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, S, S_out, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < S_out

    base = x_ptr + pid_b * S
    i0 = 2 * offs
    x0 = tl.load(base + i0, mask=mask, other=0.0)
    x1 = tl.load(base + i0 + 1, mask=mask, other=0.0)

    # mish(x) = x * tanh(softplus(x))
    m0 = x0 * tl.math.tanh(_softplus(x0))
    m1 = x1 * tl.math.tanh(_softplus(x1))

    res = (m0 + m1) * 0.5

    tl.store(out_ptr + pid_b * S_out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        S_out = S // 2
        out = torch.empty((B, S_out), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (B, triton.cdiv(S_out, BLOCK_SIZE))
        _mish_avgpool1d_kernel[grid](x, out, S, S_out, BLOCK_SIZE=BLOCK_SIZE)
        return out
