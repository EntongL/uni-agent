import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fit f(u) = acos(e^u) in double precision on u in [-4, 14] with a polynomial in t.
# The result is returned as a polynomial in t = (u - c)/s (c, s chosen below) so the
# argument stays in a moderate range; coefficients are precomputed once and passed to
# the kernel as a constant pointer. Only exp/log/sqrt/pow/div are used in the kernel,
# none of which are missing from this Ascend Triton build.
_U_MIN, _U_MAX = -4.0, 14.0
_N = 28
_C = 5.0
_S = 0.75


def _fit_coeffs():
    # Gauss-Legendre nodes/weights on [-1, 1]
    nn = 64
    xs = torch.zeros(nn)
    ws = torch.zeros(nn)
    for i in range(nn):
        xi = math.cos(math.pi * (i + 0.5) / nn)
        for _ in range(80):
            p0 = 1.0
            p1 = xi
            for k in range(2, nn):
                p0, p1 = p1, ((2 * k - 1) * xi * p1 - (k - 1) * p0) / k
            dp = nn * (xi * p1 - p0) / (xi * xi - 1.0)
            xi -= p1 / dp
        xs[i] = xi
        ws[i] = 2.0 / (nn * (1 - xi * xi) * dp)
    # map to [u_min, u_max]
    a = 0.5 * (_U_MAX - _U_MIN)
    b = 0.5 * (_U_MAX + _U_MIN)
    xs = a * xs + b
    ws = 0.5 * a * ws
    t = (xs - _C) / _S
    u = xs
    p = torch.exp(u)
    p = torch.clamp(p, -0.9999999, 0.9999999)
    f = 1.57079632679489661923 - torch.log(p + torch.sqrt(1.0 - p * p))
    # least squares for degree N polynomial in t
    maxdeg = _N + 4
    X = torch.zeros(nn, maxdeg + 1)
    for k in range(maxdeg + 1):
        X[:, k] = t ** k
    w = ws
    XtX = (X * w[:, None]).T @ X
    Xty = (X * w[:, None]).T @ f
    XtX[_N, _N] += 1e-9  # light ridge for numerical stability
    coef = torch.linalg.solve(XtX[: _N + 1, : _N + 1], Xty[: _N + 1])
    # residual check (informational)
    fit = torch.zeros(nn)
    for k in range(_N, -1, -1):
        fit = fit * t + coef[k]
    resid = (fit - f).abs().max().item()
    print(f"[pow_acos fit] max |err| = {resid:.3e} rad", flush=True)
    return coef


_COEF = _fit_coeffs()


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, coef_ptr, n, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    u = tl.log(x) * base
    t = (u - 5.0) / 0.75
    c = tl.load(coef_ptr + 28)
    for k in range(27, -1, -1):
        c = c * t + tl.load(coef_ptr + k)
    tl.store(out_ptr + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent
        self._coef = _COEF

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _pow_acos_kernel[grid](x, out, self._coef, n, self.power_base, BLOCK=BLOCK)
        return out
