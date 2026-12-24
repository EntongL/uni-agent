import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_stats(X, MEAN, VAR, N, C, H, W,
                    HW, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    total = N * HW
    # pass 1: mean
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in tl.range(0, N):
        base = X + (n * C + c) * HW
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < HW
            v = tl.load(base + idx, mask=m, other=0.0)
            acc += v
    mean = tl.sum(acc) / total
    tl.store(MEAN + c, mean)
    # pass 2: unbiased var
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in tl.range(0, N):
        base = X + (n * C + c) * HW
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < HW
            v = tl.load(base + idx, mask=m, other=0.0)
            d = v - mean
            acc2 += d * d
    ss = tl.sum(acc2)
    var = ss / (total - 1)
    tl.store(VAR + c, var)


@triton.jit
def _pool_bn_fused(X, MEAN, VAR, WT, BS, OUT,
                   N, C, H, W, OH, OW, eps,
                   HW, K: tl.constexpr, S: tl.constexpr, BLOCK_OW: tl.constexpr):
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
    for ow0 in tl.range(0, OW, BLOCK_OW):
        ow = ow0 + tl.arange(0, BLOCK_OW)
        owm = ow < OW
        acc = tl.zeros((BLOCK_OW,), dtype=tl.float32)
        cnt = tl.zeros((BLOCK_OW,), dtype=tl.float32)
        for dh in tl.static_range(K):
            h = h0 + dh
            hok = (h >= 0) & (h < H)
            for dw in tl.static_range(K):
                w = ow * S + dw
                wok = (w >= 0) & (w < W) & owm
                ok = wok & hok
                ptr = xbase + h * W + w
                val = tl.load(ptr, mask=ok, other=0.0)
                acc += val
                cnt += ok.to(tl.float32)
        cnt_safe = tl.where(cnt > 0, cnt, 1.0)
        mean_x = acc / cnt_safe
        y = mean_x * scale + shift
        optr = obase + oh * OW + ow
        tl.store(optr, y, mask=owm)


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
            mean_t = torch.empty((C,), device=x.device, dtype=torch.float32)
            var_t = torch.empty((C,), device=x.device, dtype=torch.float32)
            _bn_train_stats[(C,)](x, mean_t, var_t, N, C, H, W, HW,
                                  BLOCK=max(1, triton.next_power_of_2(HW)))
            mean_src = mean_t
            var_src = var_t
        else:
            mean_src = self.bn_running_mean
            var_src = self.bn_running_var
        BLOCK_OW = max(1, triton.next_power_of_2(OW))
        grid = (N * C * OH,)
        _pool_bn_fused[grid](x, mean_src, var_src, self.bn_weight, self.bn_bias,
                             out, N, C, H, W, OH, OW, self.eps, HW,
                             K=K, S=S, BLOCK_OW=BLOCK_OW)
        return out
