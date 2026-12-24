import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_stats_kernel(x_ptr, running_mean_ptr, running_var_ptr, num_batches_ptr,
                       C, sC, sCDHW, S, shift, total,
                       Nc, Hc, Wc, Dc, BLOCK: tl.constexpr):
    # one program per channel c ; reduce over (N,D,H,W) per channel.
    # canonical affine-in-r full-range scan (shift-general).
    c = tl.program_id(0)
    m = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    for start in range(0, S, BLOCK):
        r = start + tl.arange(0, BLOCK)
        k = r % Wc
        j = (r // Wc) % Hc
        i = (r // (Hc * Wc)) % Dc
        b = r // (Dc * Hc * Wc)
        d = (b - shift) % Nc
        h = (i - shift) % Dc
        w = (j - shift) % Hc
        kk = (k - shift) % Wc
        idx = ((d * sC + c * sC) + (h * sCDHW + w * sC + kk))
        val = tl.load(x_ptr + c * sC + idx).to(tl.float32)
        m += val
        m2 += val * val
    mean = m / total
    var = (m2 / total - mean * mean) / (total - 1)
    tl.store(running_mean_ptr + c, mean)
    tl.store(running_var_ptr + c, var)
    tl.store(num_batches_ptr + c, 1)


@triton.jit
def _bn3d_apply_kernel(x_ptr, running_mean_ptr, running_var_ptr,
                       weight_ptr, bias_ptr, out_ptr,
                       C, sC, sCDHW, S, shift, eps,
                       Nc, Hc, Wc, Dc, BLOCK: tl.constexpr):
    # out[c,b,i,j,k] = norm(x[c, b-shift, i-shift, j-shift, k-shift]).
    c = tl.program_id(0)
    mu = tl.load(running_mean_ptr + c)
    va = tl.load(running_var_ptr + c)
    w = tl.load(weight_ptr + c)
    bb = tl.load(bias_ptr + c)
    std = tl.sqrt(va + eps)
    for start in range(0, S, BLOCK):
        r = start + tl.arange(0, BLOCK)
        k = r % Wc
        j = (r // Wc) % Hc
        i = (r // (Hc * Wc)) % Dc
        b = r // (Dc * Hc * Wc)
        d = (b - shift) % Nc
        h = (i - shift) % Dc
        w2 = (j - shift) % Hc
        kk = (k - shift) % Wc
        sidx = (d * sC + h * sCDHW + w2 * sC + kk)
        oidx = (b * sC + i * sCDHW + j * sC + k)
        val = tl.load(x_ptr + c * sC + sidx).to(tl.float32)
        y = (val - mu) / std * w + bb
        tl.store(out_ptr + c * sC + oidx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        N, C, D, H, W = x.shape
        s = self.roll_amount
        dev = x.device
        eps = bn.eps
        training = bn.training

        sC = D * H * W          # per-channel stride
        sCDHW = D * H * W       # per-d stride (D*H*W)
        S = N * D * H * W       # per-channel reduction elements
        total = float(S)
        BLOCK = 1024

        wt = bn.weight
        bs = bn.bias
        if training:
            rm = torch.empty(C, device=dev, dtype=torch.float32)
            rv = torch.empty(C, device=dev, dtype=torch.float32)
            nb = torch.zeros(1, device=dev, dtype=torch.int64)
            _bn3d_stats_kernel[(C,)](
                x, rm, rv, nb,
                C, sC, sCDHW, S, s, total,
                N, H, W, D, BLOCK,
                num_warps=8)
            bn.running_mean.copy_(rm)
            bn.running_var.copy_(rv)
            bn.num_batches_tracked += 1
        else:
            rm = bn.running_mean
            rv = bn.running_var
        out = torch.empty_like(x)
        _bn3d_apply_kernel[(C,)](
            x, rm, rv, wt, bs, out,
            C, sC, sCDHW, S, s, eps,
            N, H, W, D, BLOCK,
            num_warps=8)
        return out
