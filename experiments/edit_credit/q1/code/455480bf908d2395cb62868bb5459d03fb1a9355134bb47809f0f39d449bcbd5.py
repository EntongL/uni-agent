import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_stats_kernel(x_ptr, running_mean_ptr, running_var_ptr, num_batches_ptr,
                       C, sC, sCDHW, T, shift, total, BLOCK):
    # one program per channel c ; reduce over the full per-channel spatial set.
    # Partition: 32 tiles t, tile t reads exactly the (d,i,j,k)=t element across all b.
    # within tile: d=t, i=t, j=t, k=t, b=r//32, c=r%32  (c in [0,32))  affine-in-r.
    c = tl.program_id(0)
    m = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    for t in tl.static_range(0, 32):
        tt = t + shift
        const = tt * (3 * sC + sCDHW) + shift
        for start in tl.static_range(0, T, BLOCK):
            r = start + tl.arange(0, BLOCK)
            idx = const + r * sC + (r % 32) * sCDHW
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
                       C, sC, sCDHW, T, shift, eps, BLOCK):
    # one program per channel c ; out[c,b,d,i,j,k] = norm(x[c,d-s,i-s,j-s,k-s]).
    # Partition: 32 tiles t (d=t,i=t,j=t,k=t), within tile b=r//32, c=r%32.
    c = tl.program_id(0)
    mu = tl.load(running_mean_ptr + c)
    va = tl.load(running_var_ptr + c)
    w = tl.load(weight_ptr + c)
    bb = tl.load(bias_ptr + c)
    std = tl.sqrt(va + eps)
    for t in tl.static_range(0, 32):
        tt = t + shift
        const = tt * (3 * sC + sCDHW) + shift
        for start in tl.static_range(0, T, BLOCK):
            r = start + tl.arange(0, BLOCK)
            oidx = const + r * sC + (r % 32) * sCDHW
            sidx = oidx + 4 * shift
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

        sC = D * H * W          # 32768
        sCDHW = D * H * W       # 32768
        total = N * D * H * W   # 131072
        T = N * D * H * W // 32 # 4096
        BLOCK = 1024

        wt = bn.weight
        bs = bn.bias
        if training:
            rm = torch.empty(C, device=dev, dtype=torch.float32)
            rv = torch.empty(C, device=dev, dtype=torch.float32)
            nb = torch.zeros(1, device=dev, dtype=torch.int64)
            _bn3d_stats_kernel[(C,)](
                x, rm, rv, nb,
                C, sC, sCDHW, T, s, total, BLOCK,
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
            C, sC, sCDHW, T, s, eps, BLOCK,
            num_warps=8)
        return out
