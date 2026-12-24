import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_bn_fused(X, MEAN, VAR, WT, BS, OUT,
                   N, C, H, W, OH, OW, eps,
                   HW, K: tl.constexpr, S: tl.constexpr,
                   OWP: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0)
    oh = pid % OH
    nc = pid // OH
    c = nc % C
    n = nc // C
    rm = tl.load(MEAN + c)
    rv = tl.load(VAR + c)
    wt = tl.load(WT + c)
    bs = tl.load(BS + c)
    rstd = 1.0 / tl.sqrt(rv + eps)
    scale = wt * rstd
    shift = bs - rm * scale
    xbase = X + (n * C + c) * HW
    obase = OUT + (n * C + c) * (OH * OW)
    h0 = oh * S
    dh = tl.arange(0, KP)
    owi = tl.arange(0, OWP)
    dw = tl.arange(0, KP)
    # 3D gather tile: [dh, ow, dw]
    h = h0 + dh[:, None, None]
    w = owi[None, :, None] * S + dw[None, None, :]
    dhm = (dh < K)[:, None, None]
    dwm = (dw < K)[None, None, :]
    hok = (h >= 0) & (h < H)
    wok = (w >= 0) & (w < W)
    owm = (owi < OW)[None, :, None]
    ok = dhm & dwm & hok & wok & owm
    ptr = xbase + h * W + w
    val = tl.load(ptr, mask=ok, other=0.0)
    cnt = tl.sum(tl.sum(ok.to(tl.float32), 2), 0)  # dw then dh -> [OWP]
    acc = tl.sum(tl.sum(val, 2), 0)               # dw then dh -> [OWP]
    cnt_safe = tl.where(cnt > 0, cnt, 1.0)
    mean_x = acc / cnt_safe
    y = mean_x * scale + shift
    optr = obase + oh * OW + owi
    tl.store(optr, y, mask=(owi < OW))


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.eps = 1e-05
        self.bn_weight = nn.Parameter(torch.ones(in_channels))
        self.bn_bias = nn.Parameter(torch.zeros(in_channels))
        self.register_buffer('bn_running_mean', torch.zeros(in_channels))
        self.register_buffer('bn_running_var', torch.ones(in_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        OH = (H - K) // S + 1
        OW = (W - K) // S + 1
        HW = H * W
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        if self.training:
            mean_src = x.mean(dim=(0, 2, 3)).to(torch.float32)
            var_src = x.var(dim=(0, 2, 3), unbiased=True).to(torch.float32)
        else:
            mean_src = self.bn_running_mean
            var_src = self.bn_running_var
        OWP = triton.next_power_of_2(OW)
        KP = triton.next_power_of_2(K)
        grid = (N * C * OH,)
        _pool_bn_fused[grid](x, mean_src, var_src, self.bn_weight, self.bn_bias,
                             out, N, C, H, W, OH, OW, self.eps, HW,
                             K=K, S=S, OWP=OWP, KP=KP)
        return out
