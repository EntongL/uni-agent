import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused channel-wise elementwise:  out[b,c,h,w] = prelu(tanh(x[b,c,h,w]), weight[c])
#   tanh(t) = t if t >= 0 else weight[c] * t
# PReLU here is channel-wise (num_parameters == C): each channel has its own learnable slope.
@triton.jit
def _tanh_prelu_kernel(X, W, OUT, HW,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    x_base = X + pid * HW
    w_base = W + (pid // HW)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    xv = tl.load(x_base + offs, mask=mask)
    wv = tl.load(w_base)
    # tanh in fp32 for accuracy (xv loaded as fp32)
    et = tl.exp(xv * 2.0)
    tanh_v = (et - 1.0) / (et + 1.0)
    pos = tl.where(tanh_v >= 0.0, 1.0, wv)
    res = tanh_v * pos
    tl.store(OUT + pid * HW + offs, res.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.num_parameters = int(num_parameters)

    def forward(self, x):
        dev = x.device
        if x.dim() != 4:
            raise RuntimeError("tanh+PReLU operator expects a 4D (B,C,H,W) input")
        B, C, H, W = x.shape
        HW = H * W
        weight = self.prelu.weight  # shape (C,)
        x2d = x.contiguous().view(B * C, HW)
        out2d = torch.empty_like(x2d)
        BLOCK_SIZE = 1024
        nblocks = triton.cdiv(HW, BLOCK_SIZE)
        grid = (B * C * nblocks,)
        _tanh_prelu_kernel[grid](x2d, weight, out2d, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out2d.view(B, C, H, W)
