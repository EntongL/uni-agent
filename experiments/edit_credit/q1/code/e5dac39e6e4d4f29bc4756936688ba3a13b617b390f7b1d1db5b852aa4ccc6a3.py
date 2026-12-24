import sys
import builtins
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

_NP = 16
_CH1 = 2
_CH2 = 8
_CT = 8

_TRRANGE = getattr(builtins, 'range', None)
if not callable(_TRRANGE):
    _TRRANGE = None


@triton.jit
def _pc(x_ptr, acc_ptr, N, K, NP: tl.constexpr,
        CH1: tl.constexpr, CH2: tl.constexpr, CT: tl.constexpr):
    i = tl.program_id(0)
    c0 = tl.arange(0, CH1)
    c1 = c0 + CH1
    off = c0[:, None] * CH2 + c1[None, :]
    Kc: tl.constexpr = K // CT
    for k0 in range(0, K, CT):
        r0 = tl.arange(0, CT)
        rk = k0 + r0
        cnt = tl.zeros((CT,), tl.int32)
        for j in range(0, N, CH1 * CH2 * NP):
            for t in tl.static_range(Kc):
                ct = t * CT + r0
                mct = ct < K
                cnt += tl.sum(tl.load(x_ptr + (j + i * CH1 * CH2) + off[:, :, None] + ct[None, None, :],
                                      mask=mct[None, None, :], other=0.0) > x[N + rk])
        cnt[0] = 0
        tl.store(acc_ptr + i * K + rk, cnt)


@triton.jit
def _red(acc_ptr, cntp, N, K, NP: tl.constexpr, CT: tl.constexpr):
    Kc: tl.constexpr = K // CT
    for k0 in range(0, K, CT):
        r0 = tl.arange(0, CT)
        rk = k0 + r0
        acc = tl.zeros((CT,), tl.int32)
        for i in range(NP):
            acc += tl.load(acc_ptr + i * K + rk)
        acc[0] = 0
        tl.store(cntp + rk, acc)


def _global_topk_elu_flat(x_flat, N, K):
    if K <= 0:
        return torch.empty((0,), dtype=x_flat.dtype, device=x_flat.device)
    x = x_flat.to(torch.float32)
    if x.dim() != 1 or x.stride(0) != 1:
        x = x.contiguous()
    dev = x.device
    cnt = torch.empty(N + K, dtype=torch.float32, device=dev)
    acc = torch.zeros(_NP * K, dtype=torch.int32, device=dev)
    _pc[(_NP,)](x, acc, N, K, _NP, _CH1, _CH2, _CT)
    cntp = torch.empty(K, dtype=torch.int32, device=dev)
    _red[(1,)](acc, cntp, N, K, _NP, _CT)
    vals = cntp.to(torch.float32)
    return torch.where(vals > 0, vals, torch.exp(vals) - 1)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        dev = x.device
        if x.dim() == 1:
            xf = x.reshape(-1)
            n0 = xf.numel()
            if k >= n0:
                return F.elu(xf)
            return _global_topk_elu_flat(xf, n0, k)
        nd = x.dim()
        total = x.numel()
        kcap = min(k, total)
        xflat = x.reshape(-1)
        flat = _global_topk_elu_flat(xflat, total, kcap)
        if nd == 2:
            R, C = x.shape
            pos = torch.arange(total - kcap, total, device=dev)
            ridx = pos // C
            cidx = pos % C
            out = torch.empty(R, C, dtype=x.dtype, device=dev)
            out[ridx, cidx] = flat
            return out
        return flat.reshape(list(x.shape)[: nd - 1] + [kcap])


def _make_dummy():
    m = ModelNew(128)
    x = torch.randn(64, 128)
    return m, x
