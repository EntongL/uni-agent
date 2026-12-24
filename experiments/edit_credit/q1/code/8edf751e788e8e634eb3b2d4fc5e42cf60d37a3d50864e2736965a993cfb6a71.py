import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_bcast_stats(x_ptr, mean_ptr, rvar_ptr,
                      B, C, T,
                      BT: tl.constexpr, CB: tl.constexpr,
                      BS: tl.constexpr):
    c = tl.program_id(0).to(tl.int64)
    # row-major linear over (B,T): r = b*T + t ; idx = b*C*T + t*C + c
    r = tl.arange(0, BT)
    r64 = r.to(tl.int64)
    bb = (r64 // T).to(tl.int32)
    tt = (r64 % T).to(tl.int32)
    base64 = bb.to(tl.int64) * (C * T) + tt.to(tl.int64) * C + c
    bidx64 = base64[:, None] + tl.arange(0, CB)[None, :]
    acc_s = tl.zeros((BT,), dtype=tl.float32)
    acc_q = tl.zeros((BT,), dtype=tl.float32)
    for s0 in tl.range(0, T, BS):
        s64 = s0.to(tl.int64) + tl.arange(0, BS).to(tl.int64)
        idx2d64 = bidx64[:, None] + s64[None, :]
        m2d = (s64[None, :] < T) & (tl.arange(0, CB)[None, :] < C)
        v = tl.load(x_ptr + idx2d64, mask=m2d, other=0.0).to(tl.float32)
        acc_s += tl.sum(v, 1)
        acc_q += tl.sum(v * v, 1)
    n = (B * T).to(tl.float32)
    mu = (tl.sum(acc_s) / n).to(mean_ptr.dtype.element_ty)
    var = tl.maximum(tl.sum(acc_q) / n - mu * mu, 0.0)
    rvar = var.to(rvar_ptr.dtype.element_ty)
    tl.store(mean_ptr + c, mu)
    tl.store(rvar_ptr + c, rvar)


@triton.jit
def _bn1d_bcast_apply(x_ptr, mean_ptr, rvar_ptr, w_ptr, b_ptr, o_ptr,
                      B, C, T, eps,
                      AFF: tl.constexpr, CB: tl.constexpr):
    cb = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    r64 = m * C + cb
    bb = (r64 // C).to(tl.int32)
    cc = (r64 % C).to(tl.int32)
    t64 = tl.arange(0, T).to(tl.int64)
    idx64 = (bb.to(tl.int64) * (C * T) + cc.to(tl.int64)) + t64 * C
    mask = t64 < T
    v = tl.load(x_ptr + idx64, mask=mask, other=0.0).to(tl.float32)
    mu = tl.load(mean_ptr + cc)
    rv = tl.load(rvar_ptr + cc)
    sd = tl.sqrt(rv.to(tl.float32) + eps)
    z = (v - mu) / sd
    if AFF:
        wv = tl.load(w_ptr + cc)
        bv = tl.load(b_ptr + cc)
        z = z * wv + bv
    tl.store(o_ptr + idx64, z.to(o_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum,
            affine=affine, track_running_stats=track_running_stats)
        self._bn1d_affine = bool(affine)
        self._bn1d_eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        x64 = x.contiguous()
        dev = x64.device
        dt = x64.dtype
        xp = x64.to(torch.float32)
        xpt = xp.permute(1, 0, 2)  # C,B,T strided view; base contiguous -> no clone in Triton

        CB = 32
        CB = min(CB, C)
        BS = min(64, T)
        mean32 = torch.empty((C,), device=dev, dtype=torch.float32)
        rvar32 = torch.empty((C,), device=dev, dtype=torch.float32)
        BT = B * T
        _bn1d_bcast_stats[(C,)](xpt, mean32, rvar32, B, C, T,
                                BT=BT, CB=CB, BS=BS)

        wdt = dt
        w32 = self.batch_norm.weight.to(dt) if self._bn1d_affine else x64
        b32 = self.batch_norm.bias.to(dt) if self._bn1d_affine else x64
        ydt = torch.empty((C, B, T), device=dev, dtype=dt)
        _bn1d_bcast_apply[(C * B, T)](xpt, mean32, rvar32, w32, b32, ydt,
                                      B, C, T, float(self._bn1d_eps),
                                      AFF=bool(self._bn1d_affine), CB=CB)

        y = ydt.permute(1, 0, 2).contiguous()  # (B,C,T) contiguous single-view tensor
        yb = y.unsqueeze(0).expand(2, B, C, T).contiguous()  # out == torch.stack([y, y])
        return yb


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
