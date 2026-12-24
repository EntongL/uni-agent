import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_fused_kernel(
    X, Other, Gamma, Beta, Out,
    running_mean, running_var,
    N, H, C,
    BLOCK_SIZE: tl.constexpr,
    momentum: tl.constexpr,
    eps: tl.constexpr,
):
    # grid = (N, C). Each block owns one (n, c) channel (H contiguous elems).
    # Fuses the BN reduction (mean/var) with normalize + bitwise_xor so the
    # per-channel mean/var used for normalization is the exact value computed
    # by this kernel, mirroring the reference's single fused batch_norm kernel.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base_off = (n * C + c) * H
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H

    x = tl.load(X + base_off + offs, mask=mask, other=0.0)

    inv = 1.0 / H
    mu = tl.sum(x, axis=0) * inv
    y = x - mu
    varu = tl.sum(y * y, axis=0) * inv

    # update running stats (train mode), matching nn.BatchNorm2d
    rm = tl.load(running_mean + c)
    rv = tl.load(running_var + c)
    tl.store(running_mean + c, (1.0 - momentum) * rm + momentum * mu)
    tl.store(running_var + c, (1.0 - momentum) * rv + momentum * varu)

    gamma = tl.load(Gamma + c)
    beta = tl.load(Beta + c)
    # reciprocal form, matching PyTorch's batch_norm pointwise: ((x-mu)/sqrt(v+eps))*g + b
    rstd = 1.0 / tl.sqrt(varu + eps)
    xn = (x - mu) * rstd
    xn = xn * gamma + beta

    xi = xn.to(tl.int32)
    oi = tl.load(Other + base_off + offs, mask=mask, other=0).to(tl.int32)
    out = (xi ^ oi).to(tl.float32)
    tl.store(Out + base_off + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = tuple(other_shape)
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(self.other_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        eps = float(self.batch_norm.eps)
        momentum = float(self.batch_norm.momentum)
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        other = self.other

        out = torch.empty_like(x)
        HS = max(triton.next_power_of_2(HW), 1)
        _bn_xor_fused_kernel[(B, C)](
            x, other, gamma, beta, out,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            B, HW, C,
            BLOCK_SIZE=HS, momentum=momentum, eps=eps,
        )
        return out
