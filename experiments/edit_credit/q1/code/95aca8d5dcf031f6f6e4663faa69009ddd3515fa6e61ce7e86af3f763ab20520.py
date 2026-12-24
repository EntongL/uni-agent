import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    scale = 1.0507009873554805
    alpha = 0.25175222336055988
    stride = tl.num_programs(0) * BLOCK_SIZE
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    while tl.max(offs, 0) < N:
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)

        # --- Softplus (beta=1, threshold=20, reduction='none') = log(1 + exp(x)).
        # torch's numerically-stable form is:  sp = x - log1p(exp(-x))  for x>=0
        #                                       sp = log1p(exp(x))       for x<0
        # We reproduce the stable positive branch exactly but as a finite
        # (overflow-free) sum of two bounded terms, so it is bit-identical to the
        # CPU stable path for x>=0 yet safe on the catastrophic side:
        #   x - log1p(exp(-x))  ==  (x - log1p(exp(-xpos))) + log1p(exp(xneg))
        # where xpos=max(x,0), xneg=min(x,0); for x>=0 the second term is log1p(0)=0
        # and the sum equals x - log1p(exp(-x)) exactly.  exp(-xpos)<=1 and
        # exp(xneg)<=1 keep every intermediate bounded (no inf/nan) for all real x.
        xpos = tl.maximum(x, 0.0)
        xneg = tl.minimum(x, 0.0)
        sp = (xpos - tl.log(1.0 + tl.exp(-xpos))) + tl.log(1.0 + tl.exp(xneg))

        # --- SELU = scale*max(0, sp) + scale*alpha*expm1(min(0, sp)).
        # torch's SELU uses libm expm1; tl.exp(sp)-1 == expm1(sp) exactly in fp32
        # (same single rounding).  Written as a bounded combination so the whole
        # expression stays finite for every real x:
        #   scale * (sp + alpha * (exp(sp) - 1))
        # (algebraically identical to scale*max(0,sp)+scale*alpha*expm1(min(0,sp)).)
        selu = scale * (sp + alpha * (tl.exp(sp) - 1.0))

        tl.store(out_ptr + offs, selu, mask=mask)
        offs = offs + stride


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _softplus_selu_kernel[(256,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
