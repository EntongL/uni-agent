import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out, C, N, stride_c, stride_n):
    pid = tl.program_id(0)
    n = pid % N
    b = pid // N

    base = X + (b * N + n) * stride_n

    # C is a power-of-two bound (>= channel count). We always use C values.
    offs_c = tl.arange(0, C)

    ptrs = base + offs_c * stride_c
    x = tl.load(ptrs)

    # tanh: 2 * sigmoid(2x) - 1, numerically stable
    e = tl.exp(-2.0 * x)
    se = 1.0 + e
    tanh_x = (se - e) / se

    # softmax over the channel axis
    mx = tl.max(tanh_x, 0)
    e2 = tl.exp(tanh_x - mx)
    s = tl.sum(e2, 0)
    res = e2 / s

    out_ptrs = Out + (b * N + n) * stride_n + offs_c * stride_c
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[1]
        N = 1
        for d in shape[2:]:
            N = N * d

        out = torch.empty_like(x)
        C_pow2 = triton.next_power_of_2(C)
        grid = (shape[0] * N,)
        _tanh_softmax_kernel[grid](x, out, C_pow2, N, C * N, 1)
        return out
