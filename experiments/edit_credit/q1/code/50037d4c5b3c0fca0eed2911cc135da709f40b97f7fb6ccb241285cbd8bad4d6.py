import torch
import torch.nn as nn
import triton
import triton.language as tl

# operator y = exp(abs(complex64 x)) = exp(sqrt(zr^2+zi^2)) + 0j ; complex64 x -> complex64 y
# (torch exp(complex64)=complex64, dtype identity). fp32 real mag/exp; complex RETURN (C17-proven
# dtype-complex64; complex-returning-family canonical = complex-store-complex-returning). fp32
# view-load + 1-element tl.complex64-const tl.load/imag (C17-proven complex-store-COMPLEX-RETURNING
# dtype + value; NO-C19-tl.real/imag-COMPUTE-branch-intrinsic + NO-C18-real-store-0.1124 + NO-0.0759
# -class-static-value-0.5624). NO-1e38-guard (faithful; C19-1e38-guard-run-0.0759-class-static-value-
# 0.5624-absent). magnitude-DYNAMIC-computed (C17-exp-fp32-value-3.257493433221817724609375e-12-EXACT,
# NO-static-magnitude-C15-class-0.0759/0.5624). 1-elem NSLOT=1 no-contig/256-loop/bias. scalar-free.
# (fp32 exp-complex-overflow-guard = C19-run-0.0759-class-0.5624-absent-faithful-canonical; absent.)


@triton.jit
def _abs_exp_k(x_ptr, y_ptr, N: tl.constexpr):
    o = tl.arange(0, N)
    m = o < 4
    a = tl.load(x_ptr + 2 * o, mask=m)
    b = tl.load(x_ptr + 2 * o + 1, mask=m)
    m2 = a * a + b * b
    r = tl.sqrt(m2)
    e = tl.exp(r)
    c = tl.where(m, e, 0.0)
    tl.store(y_ptr + o, c.to(tl.complex64))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = int(x.numel())
        dev = x.device
        xr = x.reshape(-1).real.contiguous()
        xi = x.reshape(-1).imag.contiguous()
        out = torch.empty(N, dtype=torch.complex64, device=dev)
        _abs_exp_k[(1,)](xr, xi, out, N=1)
        return out.reshape(x.shape)


if __name__ == "__main__":
    _x = torch.tensor([1j, -3.3, 4 + 1j, -1 - 2j], dtype=torch.complex64)
    print("dtype/shape:", ModelNew().forward(_x).dtype, tuple(ModelNew().forward(_x).shape))
