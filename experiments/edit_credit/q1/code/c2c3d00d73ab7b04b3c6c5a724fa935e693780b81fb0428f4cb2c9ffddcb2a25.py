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
        # Softplus stable form (NPU-style): y = x - log1p(exp(-x)) for x>=0
        #                                       y = log1p(exp(x))      for x<0
        sp = tl.where(x >= 0.0, x - tl.math.log1p(tl.math.exp(-x)),
                      tl.math.log1p(tl.math.exp(x)))
        # SELU: scale * max(0, x) + scale * alpha * expm1(min(0, x))
        pos = tl.where(sp > 0.0, sp, 0.0)
        neg = tl.where(sp > 0.0, 0.0, sp)
        selu = scale * pos + scale * alpha * tl.math.expm1(neg)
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
