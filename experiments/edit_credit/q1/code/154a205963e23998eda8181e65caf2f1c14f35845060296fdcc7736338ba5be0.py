import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, N, D, C, BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    offs_c = tl.arange(0, BLOCK_C)
    d_mask = offs_d < D
    c_mask = offs_c < C
    base = X + (pid_n * C + pid_c) * D
    x = tl.load(base + offs_c[:, None] * D + offs_d[None, :],
                mask=c_mask[:, None] & d_mask[None, :], other=float('-inf')).to(tl.float32)
    x = tl.math.tanh(x)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    r = e / s
    r = r.to(Y.dtype.element_ty)
    tl.store(Y + (pid_n * C + pid_c) * D + offs_c[:, None] * D + offs_d[None, :],
             r, mask=c_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        D = H * W
        out = torch.empty_like(x)
        BLOCK_D = max(1, triton.next_power_of_2(D))
        BLOCK_C = max(1, triton.next_power_of_2(C))
        _tanh_softmax_kernel[(N, C)](x, out, N, D, C, BLOCK_D=BLOCK_D, BLOCK_C=BLOCK_C)
        return out
