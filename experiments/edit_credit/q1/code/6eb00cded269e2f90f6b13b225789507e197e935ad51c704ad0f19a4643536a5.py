import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Y, S, BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_out_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    base = X + pid_b * S

    x0 = tl.load(base + offs_out_s * 2)
    x1 = tl.load(base + offs_out_s * 2 + 1)

    # mish via the literal expit form x * exp(x) / (1 + exp(x))
    e0 = tl.exp(x0)
    e1 = tl.exp(x1)
    m0 = x0 * e0 / (1.0 + e0)
    m1 = x1 * e1 / (1.0 + e1)

    avg = (m0 + m1) * 0.5

    tl.store(Y + pid_b * (S // 2) + offs_out_s, avg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        out = torch.empty((B, S // 2), dtype=x.dtype, device=x.device)
        BLOCK_S = 64
        grid = (B, triton.cdiv(S // 2, BLOCK_S))
        _mish_avgpool1d_kernel[grid](x, out, S, BLOCK_S=BLOCK_S)
        return out
