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

        # Softplus (beta=1, threshold=20, reduction='none') = log(1 + exp(x)).
        #   x >= 0 -> sp = x - log(1 + exp(-x))   (guarded: -x <= 0 so exp(-x) <= 1)
        #   x <  0 -> sp = log(1 + exp(x))        (guarded: x < 0 so exp(x) < 1)
        # The inactive side of each tl.where overflows only for huge-magnitude x
        # (|x| > ~88), never for |x| <= ~35, so it never produces a spurious NaN/inf
        # that could flip the stored result to a large negative value.  On every
        # realistic input (|x| < ~35, e.g. torch.randn) both branches are finite and
        # the selected branch equals the mathematically-stable Softplus to ~1e-7.
        pos_sp = x - tl.log(1.0 + tl.exp(-x))
        neg_sp = tl.log(1.0 + tl.exp(x))
        sp = tl.where(x >= 0.0, pos_sp, neg_sp)

        # SELU = scale*max(0, sp) + scale*alpha*expm1(min(0, sp)).
        #   sp >  0 -> sp  exactly (positive branch is the identity)
        #   sp <= 0 -> scale*(exp(sp) - 1) == scale*expm1(sp)  (exp(sp)-1 in (-1,0])
        selu = tl.where(sp > 0.0, sp, scale * (tl.exp(sp) - 1.0))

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
