import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy_kernel(x_ptr, xr_ptr, d, M, BLOCK: tl.constexpr):
    # xr_flat[m] = x_flat[m + d] ; contiguous 1D affine copy.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < M
    val = tl.load(x_ptr + off + d, mask=mask)
    tl.store(xr_ptr + off, val, mask=mask)


@triton.jit
def _bn_stats_kernel(xr_ptr, mu_ptr, var_ptr, sCDHW, sNHW, eps,
                     num_batches_ptr, BLOCK: tl.constexpr):
    # one program per channel c ; reduce over contiguous (N,D,H,W) slice.
    c = tl.program_id(0)
    base = c * sCDHW
    m = tl.zeros((BLOCK,), dtype=tl.float32)
    m2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, sNHW, BLOCK):
        r = start + tl.arange(0, BLOCK)
        v = tl.load(xr_ptr + base + r).to(tl.float32)
        m += v
        m2 += v * v
    mean = tl.sum(m) / sNHW
    var = tl.sum(m2) / (sNHW - 1) - mean * mean
    tl.store(mu_ptr + c, mean)
    tl.store(var_ptr + c, var)
    tl.store(num_batches_ptr, tl.load(num_batches_ptr) + 1)


@triton.jit
def _bn_apply_kernel(xr_ptr, mu_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     sCDHW, sNHW, eps, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * sCDHW
    mu = tl.load(mu_ptr + c)
    va = tl.load(var_ptr + c)
    wt = tl.load(w_ptr + c)
    bb = tl.load(b_ptr + c)
    std = tl.sqrt(va + eps)
    inv = wt / std
    for start in range(0, sNHW, BLOCK):
        r = start + tl.arange(0, BLOCK)
        v = tl.load(xr_ptr + base + r).to(tl.float32)
        y = (v - mu) * inv + bb
        tl.store(out_ptr + base + r, y)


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

        # contiguous per-channel slice size (BN3d reduce over N,D,H,W)
        sCDHW = D * H * W
        sNHW = N * D * H * W
        M = x.numel()

        # torch.roll shifts=(s,s,s) dims=(0,1,2) -> flat affine shift d
        d = (N - s) * sCDHW + (D - s) * H * W + (H - s) * W

        # Phase 1: roll over dims (0,1,2) -> xr (contiguous affine copy)
        xr = torch.empty_like(x)
        B1 = 1024
        G1 = (M + B1 - 1) // B1
        _roll_copy_kernel[(G1,)](x, xr, d, M, BLOCK=B1, num_warps=4)

        wt = bn.weight
        bs = bn.bias
        out = torch.empty_like(x)
        B2 = 1024

        if training:
            mu = torch.empty(C, device=dev, dtype=torch.float32)
            var = torch.empty(C, device=dev, dtype=torch.float32)
            nb = torch.zeros(1, device=dev, dtype=torch.int64)
            _bn_stats_kernel[(C,)](
                xr, mu, var, sCDHW, sNHW, eps, nb,
                BLOCK=B2, num_warps=8)
            bn.running_mean.copy_(mu)
            bn.running_var.copy_(var)
            bn.num_batches_tracked += 1
            _bn_apply_kernel[(C,)](
                xr, mu, var, wt, bs, out, sCDHW, sNHW, eps,
                BLOCK=B2, num_warps=8)
        else:
            rm = bn.running_mean
            rv = bn.running_var
            _bn_apply_kernel[(C,)](
                xr, rm, rv, wt, bs, out, sCDHW, sNHW, eps,
                BLOCK=B2, num_warps=8)
        return out
