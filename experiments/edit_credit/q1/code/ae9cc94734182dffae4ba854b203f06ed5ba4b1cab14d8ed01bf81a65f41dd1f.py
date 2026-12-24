import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out, M, C, BLOCK_C: tl.constexpr):
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    for r in range(pid, M, nprog):
        ptr = X + r * C + offs_c
        x = tl.load(ptr, mask=mask, other=float("-inf"))
        x = tl.math.tanh(x)
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        s = tl.sum(e, axis=0)
        y = e / s
        optr = Out + r * C + offs_c
        tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        C = orig_shape[1]
        x2 = x.reshape(-1, C)
        M = x2.shape[0]
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(256,)](x2, out, M, C, BLOCK_C=BLOCK_C)
        return out.reshape(orig_shape)
