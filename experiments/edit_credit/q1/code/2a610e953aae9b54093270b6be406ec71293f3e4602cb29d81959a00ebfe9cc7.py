import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Operator (reference):  y = PReLU( tanh(x) )  with a per-channel learnable weight.
#   tanh(x) = 2 * sigmoid(x) - 1 = 2 / (1 + exp(-2x)) - 1, computed elementwise in Triton.
#   PReLU   : y = x  if x >= 0  else  a_c * x   (a_c = 1.0, the nn.PReLU init value).
# tanh is evaluated with tl.exp2 on (6 - x) so the argument stays in [-12, 0] (no fp32 overflow).
@triton.jit
def _tanh_prelu_kernel(X, A, Out,
                       n_elem, C, H, W,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    xv = tl.load(X + offs, mask=mask, other=0.0)

    # tanh(x) = 2/(1 + e^{-2x}) - 1 ;  e^{-2x} = 2^{-(6-x)*log2(e)} ; arg (6-x) in [-12,0]
    z = 6.0 - xv
    em = tl.exp2(z * (-1.4426950408889634))
    t = 2.0 / (1.0 + em) - 1.0

    # per-channel PReLU weight (init 1.0); (h*w) is the contiguous last dim
    c = (offs // (H * W)) % C
    a_c = tl.load(A + c, mask=mask, other=0.0)

    y = tl.where(t >= 0, t, a_c * t)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        # mirror the reference learnable module (PReLU weight, init 1.0)
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        a = self.prelu.weight
        out = torch.empty_like(x)
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](x, a, out, n_elem, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
