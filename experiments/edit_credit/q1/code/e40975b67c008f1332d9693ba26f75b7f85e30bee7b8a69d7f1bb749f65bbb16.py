import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(X, OTHER, OUT,
                   weight, bias, running_mean, running_var,
                   B, C, H, W, N, eps,
                   momentum, is_training,
                   BLK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLK)
    mask = offs < N

    x = tl.load(X + ((b * C + c) * N) + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    if is_training:
        s1 = tl.sum(x, axis=0)
        s2 = tl.sum(x * x, axis=0)
        mean = s1 / N
        var = s2 / N - mean * mean
        inv_std = tl.rsqrt(var + eps)

        # update running stats in place (mirror torch in-place momentum)
        rm = tl.load(running_mean + c).item()
        rv = tl.load(running_var + c).item()
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var
        tl.store(running_mean + c, new_rm)
        tl.store(running_var + c, new_rv)
    else:
        mean = tl.load(running_mean + c).item()
        var = tl.load(running_var + c).item()
        inv_std = tl.rsqrt(var + eps)

    w = tl.load(weight + c).item()
    b0 = tl.load(bias + c).item()
    bn = (x - mean) * inv_std * w + b0

    # bitwise_xor on int32 of (bn.float() -> int) and (other -> int)
    bi = bn.to(tl.int32)
    o = tl.load(OTHER + ((b * C + c) * N) + offs, mask=mask, other=0)
    oi = o.to(tl.int32)
    r = (bi ^ oi).to(tl.float32)

    tl.store(OUT + ((b * C + c) * N) + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self._num_features = num_features

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        out = torch.empty_like(x)
        eps = self.batch_norm.eps
        momentum = self.batch_norm.momentum
        is_training = self.batch_norm.training
        grid = (B, C)
        _bn_xor_kernel[grid](
            x, self.other, out,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            B, C, H, W, N, eps,
            momentum, is_training,
            BLK=triton.next_power_of_2(N),
        )
        return out
