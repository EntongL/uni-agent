import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    a = tl.abs(x)

    # psi(a) via reflection: psi(a) = psi(1 - a) + pi * cot(pi * a)
    # Reduce the argument into [0.5, 1] using integer shifts so the
    # Chebyshev approximation below stays in its domain of validity.
    fl = tl.floor(a)
    frac = a - fl
    # Choose k so that z = a - k lands in [0.5, 1]
    k = tl.where(frac < 0.5, fl + 1, fl)
    z = a - k.to(tl.float32)

    # Chebyshev expansion of psi on [0.5, 1]
    #   psi(z) = -0.5772156649015329
    #            + 2 * sum_{j=1}^{20} (-1)^{j+1} a_j * T_{2j}(t)
    #   t = 2 * z - 1  (in [0, 1])
    t = 2.0 * z - 1.0
    c1 = 0.5
    c2 = 0.25
    c3 = 0.125
    c4 = 0.0625
    c5 = 0.03125
    c6 = 0.015625
    c7 = 0.0078125
    c8 = 0.00390625
    c9 = 0.001953125
    c10 = 0.0009765625
    c11 = 0.00048828125
    c12 = 0.000244140625
    c13 = 0.0001220703125
    c14 = 6.103515625e-05
    c15 = 3.0517578125e-05
    c16 = 1.52587890625e-05
    c17 = 7.62939453125e-06
    c18 = 3.814697265625e-06
    c19 = 1.9073486328125e-06
    c20 = 9.5367431640625e-07

    s = (c1 * (1.0 + t)
         - c2 * (1.0 + 2.0 * t * t)
         + c3 * (1.0 + 4.0 * t * t + 8.0 * t * t * t * t)
         - c4 * (1.0 + 8.0 * t * t + 8.0 * t * t * t * t)
         + c5 * (1.0 + 16.0 * t * t + 32.0 * t * t * t * t)
         - c6 * (1.0 + 32.0 * t * t + 96.0 * t * t * t * t)
         + c7 * (1.0 + 64.0 * t * t + 320.0 * t * t * t * t)
         - c8 * (1.0 + 128.0 * t * t + 896.0 * t * t * t * t)
         + c9 * (1.0 + 256.0 * t * t + 2560.0 * t * t * t * t)
         - c10 * (1.0 + 512.0 * t * t + 8960.0 * t * t * t * t)
         + c11 * (1.0 + 1024.0 * t * t + 33280.0 * t * t * t * t)
         - c12 * (1.0 + 2048.0 * t * t + 166400.0 * t * t * t * t)
         + c13 * (1.0 + 4096.0 * t * t + 885760.0 * t * t * t * t)
         - c14 * (1.0 + 8192.0 * t * t + 5008384.0 * t * t * t * t)
         + c15 * (1.0 + 16384.0 * t * t + 28672000.0 * t * t * t * t)
         - c16 * (1.0 + 32768.0 * t * t + 167772160.0 * t * t * t * t)
         + c17 * (1.0 + 65536.0 * t * t + 1006632960.0 * t * t * t * t)
         - c18 * (1.0 + 131072.0 * t * t + 6043276800.0 * t * t * t * t)
         + c19 * (1.0 + 262144.0 * t * t + 36507520000.0 * t * t * t * t)
         - c20 * (1.0 + 524288.0 * t * t + 220200768000.0 * t * t * t * t))
    psi_z = -0.5772156649015329 + 2.0 * s

    pi = 3.141592653589793
    result = psi_z + pi / tl.tan(pi * a)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
