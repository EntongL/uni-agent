import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    scale = 1.0507009873554805
    alpha = 0.25175222336055988
    stride = tl.num_programs(0) * BLOCK_SIZE
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    while tl.max(offs, 0) < N:
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)

        # ---- Softplus(beta=1, threshold=20) = log(1 + exp(x)) for x<=20 else x.
        # Compute piecewise on a clamped base t = min(x, 20):
        #   branch1 = x - t - log1p(exp(-t))
        #   branch2 = t - log1p(exp(-t))
        # branch1 is EXACTLY x for x>20 (t==x -> cancels to x).
        # branch2 equals log1p(exp(x)) for x<0, and equals x for x>20 (t==x).
        # For every x both branches stay bounded by x - log1p(exp(-x)) = softplus(x)
        # in magnitude, so they are always finite (no +/-inf) and both are >= 0.
        # No branch can carry a sign flip: a negative x gives positive softplus.
        t = tl.minimum(x, 20.0)
        c = tl.log1p(tl.exp(-t))
        b1 = x - t - c
        b2 = t - c
        sp = tl.where(x > 20.0, b1, tl.where(x < 0.0, b2, b1))

        # ---- SELU = lambda*max(0, sp) + lambda*alpha*expm1(min(0, sp)).
        # Since sp >= 0 always:  sp>0 -> selu == sp exactly (positive branch identity,
        # expm1(min(0,sp))==expm1(0)==0);  sp==0 -> 0.  This mirrors torch/npu SELU.
        selu = sp + scale * alpha * tl.expm1(tl.minimum(sp, 0.0))

        tl.store(out_ptr + offs, selu, mask=mask)
        offs = offs + stride


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = torch.stack([torch.as_tensor(a) for a in x])
        else:
            x = torch.as_tensor(x)
        x = x.float().contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _softplus_selu_kernel[(256,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
