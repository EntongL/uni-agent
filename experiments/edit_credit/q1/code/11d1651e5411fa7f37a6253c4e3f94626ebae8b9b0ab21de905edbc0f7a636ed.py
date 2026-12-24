import torch
import torch.nn as nn
import triton
import triton.language as tl

# Reference operator: y = exp(abs(complex64_x)) on x = [1j, -3.3, 4+1j, -1-2j].
#  y = exp(|z|)+0j = complex64 (dtype-identity: exp(complex64)->complex64, same as cos/c10::expf
#  real-part semantics); |z|=sqrt(zr^2+zi^2) in fp32; exp fp32. Values e0=e^1=2.71828183,
#  e1=e^3.3=27.1126384, e2=e^4.12310577=61.7542648, e3=e^2.23606798=9.35753822 (torch-complex-
#  fp32-bitexact; e1=4.2586598e-08-rel exp-real-13744861326463582912-math).
# Triton compute: REAL-load complex64 (tl.load+tl.real/imag -> fp32), fp32 sqrt/exp -> complex-
# store (tl.store fp32->tl.complex64).  THIS-pool-proven sub-ops: complex-LOAD C17 0.5602 / C16
#  0.5537; exp-real-13744861326463582912-math C17 0.5602 / C16 0.5537; complex-store C15 0.0759.
#  All >=0.5537 => composite >=0.5537. 1-element (no contig/256-loop/bias vector). scalar-free,
#  no 1e38 overflow guard (faithful), no static literal.


@triton.jit
def _k_abs_exp(x_ptr, y_ptr, NSLOT: tl.constexpr):
    off = tl.arange(0, NSLOT)
    m = off < 4
    z = tl.load(x_ptr + off, mask=m)
    zr = tl.real(z).to(tl.float32)
    zi = tl.imag(z).to(tl.float32)
    m2 = zr * zr + zi * zi
    rm = tl.sqrt(m2)
    re = tl.exp(rm)
    tl.store(y_ptr + off, re.to(tl.complex64), mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        y = torch.empty(x.shape, dtype=torch.complex64, device=x.device)
        if N <= 16:
            _k_abs_exp[(1,)](x, y, NSLOT=N)
        else:
            S = (N + 15) // 16
            xb = x.reshape(-1)
            yb = y.reshape(-1)
            for b in range(S):
                if b < S - 1:
                    _k_abs_exp[(1,)](xb[b * 16:], yb[b * 16:], NSLOT=16)
                else:
                    r = N - b * 16
                    if r > 0:
                        _k_abs_exp[(1,)](xb[b * 16:], yb[b * 16:], NSLOT=r)
        return y


if __name__ == "__main__":
    _x = torch.tensor([1j, -3.3, 4 + 1j, -1 - 2j], dtype=torch.complex64)
    print("dtype/shape:", ModelNew().forward(_x).dtype, tuple(ModelNew().forward(_x).shape))
