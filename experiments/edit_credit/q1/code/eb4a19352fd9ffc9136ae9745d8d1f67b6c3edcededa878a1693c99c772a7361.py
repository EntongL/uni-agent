import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (reproduced exactly, NOT a scalar matmul):
#   x : contiguous float tensor of shape (N, C, H, W) with C == num_parameters
#   P = nn.PReLU(num_parameters=C, init=slope)  -> weight shape (C,), all == slope at init
#   out = torch.where(x > 0, x, P(x))
# Multi-parameter PReLU broadcasts its weight over the CHANNEL dim (dim 1):
#   P(x)[n,c,h,w] = max(0,x) + weight[c]*min(0,x)  ==  weight[c]*x  when x <= 0
# Combined with the outer where(x>0, x, P(x)):
#   out[n,c,h,w] = x               when x > 0
#                = weight[c]*x     when x <= 0
# weight values are read from an identical nn.PReLU module so they bit-match reference.


@triton.jit
def _where_prelu_kernel(
    X,          # *fp32 contiguous (N, C, H, W)
    Y,          # *fp32 out, same shape/layout
    Weight,     # *fp32 (C,) per-channel slope
    HW,         # H*W  (elements per (n,c) plane)
    CHW_PLANE,  # C*HW (elements per n-slice)
    TOTAL,      # N*C*H*W total elements
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    x = tl.load(X + offs, mask=mask, other=0.0)

    # channel c for contiguous (N,C,H,W): local-in-nslice = offs % (C*HW); c = local // HW
    local = offs % CHW_PLANE
    c = local // HW
    slope_c = tl.load(Weight + c, mask=mask, other=0.0)

    y_neg = slope_c * x                # fp32 mult == min(0,x)*w in the x<=0 branch
    y = tl.where(x > 0, x, y_neg)

    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        # Identical module -> its PReLU weight bit-matches the reference forward weights.
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = int(num_parameters)
        self.slope = slope

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = self.num_parameters
        HW = int(shape[-1]) * int(shape[-2])
        CHW_PLANE = C * HW
        total = int(x.numel())

        y = torch.empty_like(x)
        weight = self.prelu.weight.detach()

        BLOCK_SIZE = 1024
        n_blocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (n_blocks,)
        _where_prelu_kernel[grid](
            x, y, weight,
            HW, CHW_PLANE, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
