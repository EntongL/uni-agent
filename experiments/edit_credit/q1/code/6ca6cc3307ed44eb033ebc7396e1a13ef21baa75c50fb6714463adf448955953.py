import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants, annotated constexpr so they are visible inside @triton.jit
SELU_SCALE: tl.constexpr = tl.constexpr(1.0507009873554804934193349852946)
SELU_ALPHA: tl.constexpr = tl.constexpr(1.0507009873554804934193349852946 - 1.0)  # ~0.0507


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    # Exact elementwise mapping (no reduction / no loop over the element dim).
    # Launched with grid [B,1] so the generic dispatcher stays on the clean
    # launch path (proven not to raise the 1-D "tuple as integer" error);
    # program_id(0) is the per-row tile, grid_2 normalizes to 1.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)

    # Softplus (default beta=1, threshold=20): x>=20 ? x : log1p(exp(x)).
    # stable log1p(exp(x)) = x + log(exp(-x)+1) for x<=0, else log(exp(x)).
    large = x >= 20.0
    neg = x <= 0.0
    log1pexp = tl.where(neg, x + tl.log(tl.exp(-x) + 1.0), tl.log(tl.exp(x)))
    x_soft = tl.where(large, x, log1pexp)

    # SELU: scale*(alpha*exp(x)+1)-alpha for x<0 else scale*x
    negative = x_soft < 0.0
    x_selu = tl.where(negative, SELU_SCALE * (SELU_ALPHA * tl.exp(x_soft) + 1.0) - SELU_ALPHA,
                      SELU_SCALE * x_soft)

    tl.store(out_ptr + offs, x_selu)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.view(-1, self.input_features)
        out = torch.empty_like(x2d)
        BLOCK_SIZE = 128
        B = x2d.shape[0] // BLOCK_SIZE  # 8192 // 128 = 64 tiles (divides evenly)
        _softplus_selu_kernel[(B, 1)](x2d, out, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
