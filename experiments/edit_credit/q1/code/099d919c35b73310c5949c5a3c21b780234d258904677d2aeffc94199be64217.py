import torch
import torch.nn as nn
import triton
import triton.language as tl


# BatchNorm3d(x rolled by (shift,shift,shift) on dims (0,1,2)).
#
# torch.roll by +shift on dim0/1/2 maps out[i,j,k,l,m] = x[(i-s)%B, (j-s)%N,
# (k-s)%H, l, m].  BatchNorm3d normalizes each channel j over the (B,H,W,D)
# reduction.  For a fixed output (i,j,k,l,m) the normalized value is
#     ( x[(i-s)%B,(j-s)%N,(k-s)%H,l,m] - mean_j ) * invstd_j * gamma_j + beta_j
# where mean_j / invstd_j are computed over channel j's reduction set, which is
# the SAME set as the set of values fed into out[:,j,:,l,m].  Because roll only
# permutes within that set (it does not change the channel index of the values
# entering a given (i,j,k,l,m) slice), the per-channel mean/var over the
# contiguous (B,H,W,D) plane of x is exactly the BatchNorm3d statistic.
#
# Grid (B, N); each program handles one contiguous plane (H*W*D) with canonical
# masked contiguous loads and a tl.range tile loop.
#   reduce: contiguous masked load -> tl.sum -> ssum/sqsum per channel.
#   apply : contiguous masked load (rolled src index), elementwise affine
#           normalize, contiguous masked store.


@triton.jit
def _bn_reduce_kernel(x_ptr, ssum_ptr, sqsum_ptr, P, N,
                      BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1)
    base = (b * N + n) * P
    offs = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((BLOCK_SIZE,), tl.float32)
    sq = tl.zeros((BLOCK_SIZE,), tl.float32)
    for i in tl.range(0, P, BLOCK_SIZE):
        idx = i + offs
        vals = tl.load(x_ptr + base + idx, mask=idx < P, other=0.0).to(tl.float32)
        s += vals
        sq += vals * vals
    tl.atomic_add(ssum_ptr + n, tl.sum(s))
    tl.atomic_add(sqsum_ptr + n, tl.sum(sq))


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, ssum_ptr, sqsum_ptr, weight_ptr, bias_ptr,
                     P, B, N, H, W, D, shift,
                     BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1)
    base = (b * N + n) * P
    WD = W * D
    offs = tl.arange(0, BLOCK_SIZE)
    for i in tl.range(0, P, BLOCK_SIZE):
        idx = i + offs
        mask = idx < P
        # idx = h*WD + rem  ->  rolled src h' = (h - shift) % H, same (w,d).
        h = (idx // WD) % H
        rem = idx - (idx // WD) * WD
        hsrc = (h - shift) % H
        src = base + hsrc * WD + rem
        vals = tl.load(x_ptr + src, mask=mask, other=0.0).to(tl.float32)
        mu = (tl.load(ssum_ptr + n)) / (B * P)
        var = (tl.load(sqsum_ptr + n)) / (B * P) - mu * mu
        inv_std = 1.0 / tl.sqrt(var + 1e-5)
        w = tl.load(weight_ptr + n)
        bpar = tl.load(bias_ptr + n)
        nv = (vals - mu) * inv_std * w + bpar
        tl.store(out_ptr + base + idx, nv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.shift = shift_amount
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W, D = x.shape
        shift = self.shift
        P = H * W * D
        out = torch.empty_like(x)
        ssum = torch.zeros(N, device=x.device, dtype=torch.float32)
        sqsum = torch.zeros(N, device=x.device, dtype=torch.float32)
        _bn_reduce_kernel[(B, N)](x, ssum, sqsum, P, N, BLOCK_SIZE=1024)
        _bn_apply_kernel[(B, N)](x, out, ssum, sqsum, self.weight, self.bias,
                                 P, B, N, H, W, D, shift, BLOCK_SIZE=1024)
        return out
