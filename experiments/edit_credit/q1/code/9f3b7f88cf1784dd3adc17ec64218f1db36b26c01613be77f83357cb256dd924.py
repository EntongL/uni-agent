import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Y, S, BLOCK_S: tl.constexpr):
    # y[b, o] = avg_pool1d(mish(x[b]))[o] = (mish(x[b,2o]) + mish(x[b,2o+1])) / 2
    # mish(t) = t * expit(t),  expit(t) = exp(-t) / (1 + exp(-t))   (stable form)
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    base = X + pid_b * S
    x0 = tl.load(base + offs * 2)
    x1 = tl.load(base + offs * 2 + 1)
    r0 = tl.exp(-x0)
    r1 = tl.exp(-x1)
    m0 = x0 * r0 / (1.0 + r0)
    m1 = x1 * r1 / (1.0 + r1)
    tl.store(Y + pid_b * (S // 2) + offs, (m0 + m1) * 0.5)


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
