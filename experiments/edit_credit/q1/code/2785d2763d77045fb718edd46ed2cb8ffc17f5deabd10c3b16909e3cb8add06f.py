import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _src_idx(idx, c, C, D, H, W, B, s):
    # idx is flattened within-channel (b,d,h,w) offset, b-major order:
    # idx = ((b*D + d)*H + h)*W + w
    w = idx % W
    r = idx // W
    h = r % H
    r2 = r // H
    d = r2 % D
    b = r2 // D
    # torch.roll shifts=+s: out[i] = in[(i - s) % size]
    sb = b - s
    sb = tl.where(sb < 0, sb + B, sb)
    sd = d - s
    sd = tl.where(sd < 0, sd + D, sd)
    # note: h is not rolled (roll dims are 0,1,2 -> B,C,D)
    lin = ((sb * C + c) * D + sd) * H * W + h * W + w
    return lin


@triton.jit
def _bn_stats_kernel(X, mean, var,
                     B, C, D, H, W, s,
                     N,
                     CHUNK: tl.constexpr):
    c = tl.program_id(0)
    blk = tl.program_id(1)
    nblk = tl.num_programs(1)

    start = blk * CHUNK
    acc = tl.zeros((CHUNK,), dtype=tl.float32)
    acc2 = tl.zeros((CHUNK,), dtype=tl.float32)
    for j in tl.range(0, N, nblk * CHUNK):
        idx = start + j + tl.arange(0, CHUNK)
        mask = idx < N
        lin = _src_idx(idx, c, C, D, H, W, B, s)
        val = tl.load(X + lin, mask=mask, other=0.0).to(tl.float32)
        acc += val
        acc2 += val * val

    s1 = tl.sum(acc, axis=0)
    s2 = tl.sum(acc2, axis=0)
    tl.atomic_add(mean + c, s1)
    tl.atomic_add(var + c, s2)


@triton.jit
def _bn_apply_kernel(X, Out, mean, var,
                     B, C, D, H, W, s, eps,
                     N,
                     CHUNK: tl.constexpr):
    c = tl.program_id(0)
    blk = tl.program_id(1)
    nblk = tl.num_programs(1)

    start = blk * CHUNK
    mu = tl.load(mean + c) / N
    # biased batch variance (matches torch batchnorm training normalization)
    va = tl.load(var + c) / N - mu * mu
    inv_std = tl.rsqrt(va + eps)

    for j in tl.range(0, N, nblk * CHUNK):
        idx = start + j + tl.arange(0, CHUNK)
        mask = idx < N
        lin = _src_idx(idx, c, C, D, H, W, B, s)
        val = tl.load(X + lin, mask=mask, other=0.0).to(tl.float32)
        norm = (val - mu) * inv_std
        tl.store(Out + c * N + idx, norm.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D, H, W = x.shape
        eps = self.bn.eps
        momentum = self.bn.momentum
        s = self.roll_amount % B
        x = x.contiguous()

        N = D * H * W
        out = torch.empty((B, C, D, H, W), dtype=x.dtype, device=x.device)

        mean_buf = torch.zeros((C,), dtype=torch.float32, device=x.device)
        var_buf = torch.zeros((C,), dtype=torch.float32, device=x.device)

        CHUNK = 1024
        nblk = (N + CHUNK - 1) // CHUNK
        nblk = min(nblk, 128)
        grid = (C, nblk)
        _bn_stats_kernel[grid](x, mean_buf, var_buf,
                               B, C, D, H, W, s, N, CHUNK=CHUNK)
        _bn_apply_kernel[grid](x, out, mean_buf, var_buf,
                               B, C, D, H, W, s, eps, N, CHUNK=CHUNK)

        if self.bn.training and self.bn.track_running_stats:
            with torch.no_grad():
                rm = self.bn.running_mean
                rv = self.bn.running_var
                mu_b = mean_buf / N
                va_b = var_buf / N - mu_b * mu_b
                rm.mul_(1.0 - momentum).add_(mu_b, alpha=momentum)
                rv.mul_(1.0 - momentum).add_(va_b, alpha=momentum)

        return out
