import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr,
                       C, H, W, N,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = (offs // (H * W)) % C
    w = tl.load(w_ptr + c, mask=mask)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # fused identity -> tanh: tanh(t) = (1 - e^(-2t)) / (1 + e^(-2t))
    e = tl.exp(-2.0 * x)
    t = (1.0 - e) / (1.0 + e)
    # PReLU per-channel: max(t,0) + w_c * min(t,0)
    pos = tl.maximum(t, 0.0)
    neg = tl.minimum(t, 0.0)
    out = pos + w * neg
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self._num_parameters = num_parameters

    def forward(self, x):
        B, C, H, W = x.shape
        N = B * C * H * W
        BLOCK_SIZE = 256
        out = torch.empty_like(x)
        weight = self.prelu.weight.detach()
        _tanh_prelu_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            x, weight, out, C, H, W, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
