import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_load(X, srcb, srcc, srcy, srcz, srcw, C, S):
    return tl.load(X + (srcb * C * S * S * S + srcc * S * S * S +
                        srcy * S * S + srcz * S + srcw))


@triton.jit
def _roll_load_f(X, srcb, srcc, srcy, srcz, srcw, C, S):
    return _roll_load(X, srcb, srcc, srcy, srcz, srcw, C, S).to(tl.float32)


@triton.jit
def _bn_reduce_kernel(X, SUM1, SUM2, B, C, S, shift, BLK: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    nprog = tl.num_programs(1)
    per_c = B * S * S * S
    offs = tl.arange(0, BLK)
    acc1 = tl.zeros((BLK,), dtype=tl.float32)
    acc2 = tl.zeros((BLK,), dtype=tl.float32)
    for t in range(p * BLK, per_c, nprog * BLK):
        idx = t + offs
        xb = (idx // S) // S // S
        rem = idx - xb * S * S * S
        yb = rem // S // S
        rem2 = rem - yb * S * S
        zb = rem2 // S
        zb2 = rem2 - zb * S
        srcb = (xb + shift) % B
        srcc = (c + shift) % C
        srcy = (yb + shift) % S
        srcz = (zb + shift) % S
        srcw = (zb2 + shift) % S
        v = _roll_load_f(X, srcb, srcc, srcy, srcz, srcw, C, S)
        acc1 += v
        acc2 += v * v
    tl.atomic_add(SUM1 + c, tl.sum(acc1))
    tl.atomic_add(SUM2 + c, tl.sum(acc2))


@triton.jit
def _bn_apply_kernel(X, OUT, MEAN, INVSTD, GAMMA, BETA, B, C, S, shift, BLK: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    nprog = tl.num_programs(1)
    per_c = S * S * S
    offs = tl.arange(0, BLK)
    base = c * per_c
    mean = tl.load(MEAN + c)
    invstd = tl.load(INVSTD + c)
    gamma = tl.load(GAMMA + c)
    beta = tl.load(BETA + c)
    for t in range(p * BLK, per_c, nprog * BLK):
        idx = base + t + offs
        xb = (idx // S) // S // S
        rem = idx - xb * S * S * S
        yb = rem // S // S
        rem2 = rem - yb * S * S
        zb = rem2 // S
        zb2 = rem2 - zb * S
        srcb = (xb + shift) % B
        srcc = (c + shift) % C
        srcy = (yb + shift) % S
        srcz = (zb + shift) % S
        srcw = (zb2 + shift) % S
        v = _roll_load_f(X, srcb, srcc, srcy, srcz, srcw, C, S)
        out = (v - mean) * invstd * gamma + beta
        tl.store(OUT + idx, out)


def _bn_stats(sum1, sum2, B, S, eps):
    n = float(B * S * S * S)
    mean = sum1 / n
    var = sum2 / n - mean * mean
    bvar = var * (n / (n - 1.0))
    invstd = bvar.add(eps).pow(-0.5)
    return mean, bvar, invstd


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        S = H
        shift = self.roll_amount
        bn = self.batchnorm
        train = self.training
        eps = float(bn.eps)

        out = torch.empty_like(x)

        if train:
            sum1 = torch.zeros(C, device=x.device, dtype=torch.float32)
            sum2 = torch.zeros(C, device=x.device, dtype=torch.float32)
            _bn_reduce_kernel[(C, 64)](x, sum1, sum2, B, C, S, shift, BLK=1024)
            mean, bvar, invstd = _bn_stats(sum1, sum2, B, S, eps)
            m = bn.momentum
            one_minus_m = 1.0 - m
            bn.running_mean = one_minus_m * bn.running_mean + m * mean
            bn.running_var = one_minus_m * bn.running_var + m * bvar
            bn.num_batches_tracked += 1
            mean_t = mean.to(x.dtype).contiguous()
            invstd_t = invstd.to(x.dtype).contiguous()
        else:
            mean_t = bn.running_mean.to(x.device).to(x.dtype).contiguous()
            invstd_t = (bn.running_var.to(x.device).to(x.dtype) + eps).pow(-0.5).contiguous()

        gamma = bn.weight.to(x.device).to(x.dtype).contiguous()
        beta = bn.bias.to(x.device).to(x.dtype).contiguous()

        _bn_apply_kernel[(C, 256)](x, out, mean_t, invstd_t, gamma, beta,
                                   B, C, S, shift, BLK=1024)
        return out
