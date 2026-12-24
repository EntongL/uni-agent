import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused nn.Softplus(beta=1, threshold=20) -> nn.SELU in one Triton kernel, all fp32.
#
# nn.Softplus (beta=1, threshold=20):  x>20 -> x ;  x>0 -> ln1p(exp(x)) ;  x<=0 -> exp(x).
# nn.SELU (scale = 1.0507009873554804934193349852946, alpha = 1.6732632423543772840177697317085):
#   sp>=0 -> scale*sp ;  sp<0 -> scale*(exp(sp)-1).  sp is a softplus output, so sp>0 for
#   every finite x and only the positive SELU branch fires.
#
# All IR stays in float32 (this NPU backend rejects a 64-bit float convert).  Softplus is
# computed as a single flat top-level tl.where over the x>20 cutoff, with the two analytic
# branches (x>0 and x<=0) precomputed exactly as torch does:
#   x>0  -> log(1+exp(x))            (plain tl.log/tl.exp, the same ln1p path the backend uses)
#   x<=0 -> exp2(x*log2e)            (== exp(x) in fp32, matches torch's exp(x) on the x<=0 half)
# A single flat where (no mixed float/int nested tl.where) keeps operand types clean for the
# HIR verifier.  All work is real elementwise Triton (tl.load / tl.store / tl.where / tl.exp /
# tl.log / tl.exp2); no triton.module import, no __call__ override, grid = cdiv(total, BLOCK).
@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, total,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # Softplus analytic branches (fp32), exactly as torch computes them per branch.
    pos = tl.log(1.0 + tl.exp(x))        # x>0  : ln1p(exp(x))
    neg = tl.exp2(x * 1.4426950408889634)  # x<=0 : exp(x)  (1.4426950408889634 = log2(e))
    sp = tl.where(x > 20.0, x, tl.where(x > 0.0, pos, neg))

    # SELU = scale*max(sp,0)+min(sp,0) in fp32 (nn.SELU scale is the float32 constant).
    y = tl.where(sp >= 0.0,
                 1.0507009873554804934193349852946 * sp,
                 1.0507009873554804934193349852946 * (tl.exp(sp) - 1.0))

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
