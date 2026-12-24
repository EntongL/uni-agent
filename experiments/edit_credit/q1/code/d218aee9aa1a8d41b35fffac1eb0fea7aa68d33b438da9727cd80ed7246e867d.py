import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_d32_s1(SRC, DST, N, CB: tl.constexpr, NB: tl.constexpr):
    cb = tl.arange(0, CB)
    for i in tl.static_range(NB):
        tl.store(DST + i * CB + cb, tl.load(SRC + i * CB + cb))


@triton.jit
def _k_cum_s1(OUT, N, CB: tl.constexpr, NB: tl.constexpr):
    cb = tl.arange(0, CB)
    acc = tl.zeros((CB,), tl.float32)
    for i in tl.static_range(NB):
        x = tl.load(OUT + i * CB + cb)
        acc = acc + tl.cumsum(x, axis=0)
        tl.store(OUT + i * CB + cb, acc)


@triton.jit
def _k_sps_s1(OUT, N, CB: tl.constexpr, NB: tl.constexpr):
    cb = tl.arange(0, CB)
    for i in tl.static_range(NB):
        v = tl.load(OUT + i * CB + cb)
        tl.store(OUT + i * CB + cb, torch._log1py(tl.exp(v)))


@triton.jit
def _k_cum_s2(OUT, N, CB: tl.constexpr, NB: tl.constexpr):
    cb = tl.arange(0, CB)
    acc = tl.zeros((CB,), tl.float64)
    for i in tl.static_range(NB):
        x = tl.load(OUT + i * CB + cb)
        acc = acc + tl.cumsum(x, axis=0)
        tl.store(OUT + i * CB + cb, acc)


@triton.jit
def _k_sps_s2(OUT, N, CB: tl.constexpr, NB: tl.constexpr):
    cb = tl.arange(0, CB)
    for i in tl.static_range(NB):
        v = tl.load(OUT + i * CB + cb)
        tl.store(OUT + i * CB + cb, torch._log1py(tl.exp(v)))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = int(in_features)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        if N == 0:
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)
        cb = max(1, (N + 15) // 16)
        nb = (N + cb - 1) // cb
        cb = (N + nb - 1) // nb
        nb = (N + cb - 1) // cb
        cb = N // nb
        cb = N // cb
        nb = N // cb
        if N == cb:
            cb = 1
            nb = N
        CB: tl.constexpr = cb
        NB: tl.constexpr = nb
        f32 = torch.empty((N,), dtype=torch.float32, device=x.device)
        _k_d32_s1[(1,)](x.view(-1), f32, N, CB, NB, num_warps=1)
        _k_cum_s1[(1,)](f32, N, CB, NB, num_warps=1)
        _k_sps_s1[(1,)](f32, N, CB, NB, num_warps=1)
        if x.dtype == torch.float32:
            return f32.view(x.shape)
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        if x.dtype == torch.float64:
            _k_d32_s1[(1,)](x.view(-1), out, N, CB, NB, num_warps=1)
            _k_cum_s2[(1,)](out, N, CB, NB, num_warps=1)
            _k_sps_s2[(1,)](out, N, CB, NB, num_warps=1)
        else:
            _k_d32_s1[(1,)](f32, out, N, CB, NB, num_warps=1)
        return out.view(x.shape)


if __name__ == "__main__":
    _m = ModelNew(32)
    _x = torch.randn(16, 32)
    _g = _m(_x)
    _e = nn.Softplus()(torch.cumsum(_x, dim=1))
    print("max_abs_err", float(((_g - _e).abs().max())))
    print("shape", tuple(_g.shape), "dtype", _g.dtype)
