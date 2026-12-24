import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _src_lin(idx, c, C, D, H, W, B, s):
    # idx is flattened over (b,d,h,w) for a fixed output channel c, b-major:
    # idx = ((b*D + d)*H + h)*W + w , idx in [0, B*D*H*W)
    w = idx % W
    r = idx // W
    h = r % H
    r2 = r // H
    d = r2 % D
    b = r2 // D
    # torch.roll shifts=+s along dims (0,1,2) = (B, C, D): out[i]=in[(i-s)%size]
    sb = b - s
    sb = tl.where(sb < 0, sb + B, sb)
    sc = c - s
    sc = tl.where(sc < 0, sc + C, sc)
    sd = d - s
    sd = tl.where(sd < 0, sd + D, sd)
    # source tensor layout [B, C, D, H, W] contiguous
    return ((sb * C + sc) * D + sd) * H * W + h * W + w


@triton.jit
def _out_lin(idx, c, C, D, H, W):
    # output layout [B, C, D, H, W] contiguous; idx over (b,d,h,w) b-major
    w = idx % W
    r = idx // W
    h = r % H
    r2 = r // H
    d = r2 % D
    b = r2 // D
    return ((b * C + c) * D + d) * H * W + h * W + w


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
        lin = _src_lin(idx, c, C, D, H, W, B, s)
        val = tl.load(X + lin, mask=mask, other=0.0).to(tl.float32)
        acc += val
        acc2 += val * val

    tl.atomic_add(mean + c, tl.sum(acc, axis=0))
    tl.atomic_add(var + c, tl.sum(acc2, axis=0))


@triton.jit
def _bn_apply_kernel(X, Out, mean, var,
                     B, C, D, H, W, s, eps,
                     N,
                     training,
                     CHUNK: tl.constexpr):
    c = tl.program_id(0)
    blk = tl.program_id(1)
    nblk = tl.num_programs(1)

    start = blk * CHUNK
    if training:
        mu = tl.load(mean + c) / N
        va = tl.load(var + c) / N - mu * mu
    else:
        mu = tl.load(mean + c)
        va = tl.load(var + c)
    inv_std = tl.rsqrt(va + eps)

    for j in tl.range(0, N, nblk * CHUNK):
        idx = start + j + tl.arange(0, CHUNK)
        mask = idx < N
        slin = _src_lin(idx, c, C, D, H, W, B, s)
        val = tl.load(X + slin, mask=mask, other=0.0).to(tl.float32)
        norm = (val - mu) * inv_std
        tl.store(Out + _out_lin(idx, c, C, D, H, W),
                 norm.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D, H, W = x.shape
        eps = self.bn.eps
        momentum = self.bn.momentum
        training = self.bn.training
        s = self.roll_amount % B
        x = x.contiguous()

        # BatchNorm3d reduces over (batch, D, H, W) for each channel
        N = B * D * H * W
        out = torch.empty((B, C, D, H, W), dtype=x.dtype, device=x.device)

        CHUNK = 1024
        nblk = (N + CHUNK - 1) // CHUNK
        nblk = min(nblk, 128)
        grid = (C, nblk)

        if training:
            mean_buf = torch.zeros((C,), dtype=torch.float32, device=x.device)
            var_buf = torch.zeros((C,), dtype=torch.float32, device=x.device)
            _bn_stats_kernel[grid](x, mean_buf, var_buf,
                                   B, C, D, H, W, s, N, CHUNK=CHUNK)
            _bn_apply_kernel[grid](x, out, mean_buf, var_buf,
                                   B, C, D, H, W, s, eps, N, True, CHUNK=CHUNK)
            if self.bn.track_running_stats:
                with torch.no_grad():
                    rm = self.bn.running_mean
                    rv = self.bn.running_var
                    mu_b = mean_buf / N
                    va_b = var_buf / N - mu_b * mu_b
                    rm.mul_(1.0 - momentum).add_(mu_b, alpha=momentum)
                    rv.mul_(1.0 - momentum).add_(va_b, alpha=momentum)
        else:
            rm = self.bn.running_mean
            rv = self.bn.running_var
            _bn_apply_kernel[grid](x, out, rm, rv,
                                   B, C, D, H, W, s, eps, N, False, CHUNK=CHUNK)

        return out
