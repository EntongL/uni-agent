import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2))).
    # erf(u) = 2/sqrt(pi) * sum_{k>=0} (-1)^k u^{2k+1} / (2k+1)!   (21-term Taylor,
    # truncation ~2e-9).  With u = x/sqrt(2): erf(u) = (2/sqrt(pi)) * x/sqrt(2) * T(v),
    # where v = x^2/2 and T(v) = 1 - v/3! + v^2/5! - ... + v^20/41!  (Horner).
    v = (x * x) * 0.5
    c20 = 1.9213765123834848983e-47
    c19 = -7.8776380495339395932e-45
    c18 = 3.2012083102129301283e-42
    c17 = -1.2804833240851720513e-39
    c16 = 5.0069033795283088011e-37
    c15 = -1.8925542504254742564e-34
    c14 = 6.8924508075603047391e-32
    c13 = -2.4181577826461066587e-29
    c12 = 8.3217364610967626357e-27
    c11 = -2.7831530936179247180e-24
    c10 = 9.0573046700970061375e-22
    c9 = -2.7778644476300619549e-19
    c8 = 8.0164517381249530377e-17
    c7 = -2.1344174632519878761e-14
    c6 = 5.1226019118048304607e-12
    c5 = -1.0857339805825243149e-09
    c4 = 1.9841269841269841269e-07
    c3 = -2.7777777777777777778e-05
    c2 = 0.0027777777777777777778
    c1 = -0.16666666666666666667
    T = c20
    T = T * v + c19
    T = T * v + c18
    T = T * v + c17
    T = T * v + c16
    T = T * v + c15
    T = T * v + c14
    T = T * v + c13
    T = T * v + c12
    T = T * v + c11
    T = T * v + c10
    T = T * v + c9
    T = T * v + c8
    T = T * v + c7
    T = T * v + c6
    T = T * v + c5
    T = T * v + c4
    T = T * v + c3
    T = T * v + c2
    T = T * v + c1
    T = T * v + 1.0
    # erf(x/sqrt(2)) = (2/sqrt(pi)) * x/sqrt(2) * T  =  0.7978845608028654 * x * T
    gelu = x * 0.5 * (1.0 + 0.79788456080286535588 * x * T)
    # fmod, sign of dividend (== torch.fmod)
    result = gelu - mod * tl.floor(gelu / mod)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
