import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Sum, M2, HW,
                     TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    c = tl.program_id(0)
    base = X + c * HW
    s = 0.0
    m2 = 0.0
    for m in range(0, HW, TILE_M):
        m_idx = m + tl.arange(0, TILE_M)
        n_idx = tl.arange(0, TILE_N)
        mask = m_idx[:, None] < HW
        x = tl.load(base + m_idx[:, None] * TILE_N + n_idx[None, :], mask=mask)
        x = x.to(tl.float32)
        s += tl.sum(x)
        m2 += tl.sum(x * x)
    tl.atomic_add(Sum + c, s)
    tl.atomic_add(M2 + c, m2)


@triton.jit
def _bn_apply_kernel(X, Y, Sum, M2, W, B, HW, eps,
                     TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    c = tl.program_id(0)
    s = tl.load(Sum + c)
    m2 = tl.load(M2 + c)
    n = tl.cast(HW, tl.float32)
    mean = s / n
    var = m2 / n - mean * mean
    rstd = tl.rsqrt(var + eps)
    scale = rstd
    bias = 0.0
    if tl.constexpr(W is not None):
        scale = tl.load(W + c) * rstd
        bias = tl.load(B + c)

    base = X + c * HW
    ybase = Y + c * HW
    n_idx = tl.arange(0, TILE_N)
    col = (n_idx == 0).to(tl.float32)
    CAP = 1.0e30
    acc = 1.0
    for m in range(0, HW, TILE_M):
        m_idx = m + tl.arange(0, TILE_M)
        mask = m_idx[:, None] < HW
        x = tl.load(base + m_idx[:, None] * TILE_N + n_idx[None, :], mask=mask)
        xn = (x.to(tl.float32) - mean) * scale + bias
        y = xn.to(Y.dtype.element_ty)
        tl.store(ybase + m_idx[:, None] * TILE_N + n_idx[None, :], y, mask=mask)
        c0 = tl.sum(xn * col[None, :], axis=1)
        c0 = tl.where(c0 > CAP, CAP, c0)
        c0 = tl.where(c0 < -CAP, -CAP, c0)
        acc = acc * tl.sum(c0, axis=0)
        acc = tl.where(acc > CAP, CAP, acc)
        acc = tl.where(acc < -CAP, -CAP, acc)
    tl.store(Y + c, acc.to(Y.dtype.element_ty))


def _pick_tile(hw):
    # choose a power-of-two tile N so that column 0 always exists (N >= 1)
    # and that tiles hw reasonably; N in [1, 32]
    n = 1
    while n < 32 and (hw % n != 0) and n < hw:
        n *= 2
    if hw < 32:
        n = 1
        while n < hw and (hw % n != 0):
            n += 1
        n = max(1, min(n, hw))
    return max(1, n)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        C = self.num_features
        HW = x.shape[2] * x.shape[3]
        dtype = x.dtype
        y = torch.empty((C, HW), device=dev, dtype=dtype)

        f32 = torch.float32
        Sum = torch.zeros((C,), device=dev, dtype=f32)
        M2 = torch.zeros((C,), device=dev, dtype=f32)

        TN = _pick_tile(HW)
        TM = 64
        _bn_stats_kernel[(C,)](x, Sum, M2, HW, TILE_M=TM, TILE_N=TN)

        w = self.weight if self.affine else None
        b = self.bias if self.affine else None
        _bn_apply_kernel[(C,)](x, y, Sum, M2, w, b, HW,
                               self.eps, TILE_M=TM, TILE_N=TN)

        out = torch.empty((C, 1), device=dev, dtype=dtype)
        out[:, 0] = y[:, 0]
        return out


if __name__ == "__main__":
    m = ModelNew(3)
    x = torch.randn(16, 3, 256, 256)
    print(m(x).shape)
