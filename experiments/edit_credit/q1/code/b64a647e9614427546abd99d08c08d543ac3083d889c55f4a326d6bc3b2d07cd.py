import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, N, HW, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask_hw = offs_hw < HW
    ptr = X + pid * N * HW + offs_hw[None, :]
    x = tl.load(ptr, mask=mask_hw[None, :], other=0.0)
    e2x = tl.exp(2.0 * x)
    x = (e2x - 1.0) / (e2x + 1.0)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    y = e / denom
    tl.store(Y + pid * N * HW + offs_hw[None, :], y, mask=mask_hw[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        B, N = x.shape[0], x.shape[1]
        HW = x.numel() // (B * N)
        out = torch.empty_like(x)
        x2 = x.view(B, N, HW)
        out2 = out.view(B, N, HW)
        BLOCK_HW = max(triton.next_power_of_2(HW), 16)
        _tanh_softmax_kernel[(B * N,)](x2, out2, N, HW, BLOCK_HW=BLOCK_HW)
        return out.view(orig_shape)
