import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_tanh_pow_kernel(
    X, Y, B, Bias,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr, PO2: tl.constexpr, E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    rk = tl.arange(0, BK)
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    y_ptrs = Y + rn[None, :] * K + rk[:, None]
    b_ptrs = B + rn[:, None] + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        y = tl.load(y_ptrs)
        b = tl.load(b_ptrs)
        a = tl.dot(x, b)
        acc = tl.fma(a, y, acc)
        x_ptrs += BK
        y_ptrs += BK
        b_ptrs += BK

    acc = tl.where(rm[:, None] < M, acc, 0.0)
    acc = tl.where(rn[None, :] < N, acc, 0.0)

    if HAS_BIAS:
        bias = tl.load(Bias + rn)
        acc += bias[None, :]

    p = tl.exp(acc)
    q = tl.exp(-acc)
    denom = p + q
    t = (p - q) / denom

    if PO2:
        r = t * t
    else:
        r = tl.exp(tl.log(t, 2) * E)

    r = tl.where(t >= 0.0, r, 0.0)
    r = tl.where(rn[None, :] < N, r, 0.0)
    r = r.to(Y.dtype.element_ty)
    optr = Y + rm[:, None] * N + rn[None, :]
    tl.store(optr, r)


def _pow2(e):
    if e <= 0:
        return True
    while e > 1 and e % 2 == 0:
        e //= 2
    return e == 1


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)
        self.w_t = None
        self.bias = None
        self.bias_is_none = True
        self.exponent_is_int = True
        self.po2 = _pow2(int(exponent))
        self.e = int(exponent)
        self.bm = 64
        self.bn = 64
        self.bk = 64

    def forward(self, x):
        if self.w_t is None:
            w_t = self.linear.weight.t().contiguous()
            self.w_t = w_t
            if self.linear.bias is not None:
                self.bias = self.linear.bias
                self.bias_is_none = False
        if not isinstance(self.exponent, int):
            self.exponent_is_int = False

        x = x.contiguous()
        if self.exponent_is_int:
            p_int = int(self.exponent)
        else:
            p_int = int(float(self.exponent))
        self.po2 = _pow2(p_int)
        self.e = p_int

        dev = x.device
        N = self.out_features
        K = self.in_features
        M = x.shape[0]
        BM = self.bm
        BN = self.bn
        BK = self.bk
        if M > 512:
            BM = 128
            BN = 128
            BK = 64

        out = torch.empty((M, N), device=dev, dtype=x.dtype)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_tanh_pow_kernel[grid](
            x, out, self.w_t, self.bias,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            HAS_BIAS=not self.bias_is_none,
            PO2=self.po2,
            E=self.e,
        )
        return out
