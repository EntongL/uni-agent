import torch
import triton
import triton.language as tl


@triton.jit
def _expm1(x):
    # expm1(x) = exp(x) - 1, computed with enough care for moderate magnitudes
    return tl.exp(x) - 1.0


@triton.jit
def _erf_taylor_erfc_comp(z):
    # For |z| >= 1 use erfc asymptotic-like via rational (Abramowitz & Stegun 7.1.26)
    # For |z| < 1 use erf Taylor-like / direct series is inaccurate; use A&S 7.1.26 for erf too
    t = 1.0 / (1.0 + 0.3275911 * z)
    # A&S 7.1.26 approximation for erf(z), valid for all z >= 0 with relative err < 1.5e-7
    poly = t * (0.254829592
                + t * (-0.284496338
                       + t * (1.421413741
                              + t * (-1.453152027
                                     + t * 1.061405429))))
    err = 1.0 - poly * tl.exp(-(z * z))
    return err


@triton.jit
def _erf(x):
    ax = tl.abs(x)
    # A&S 7.1.26 gives erf directly for argument z=ax (0..inf), error ~1.5e-7
    z = ax
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592
                + t * (-0.284496338
                       + t * (1.421413741
                              + t * (-1.453152027
                                     + t * 1.061405429))))
    mag = 1.0 - poly * tl.exp(-(z * z))
    return tl.where(x >= 0, mag, -mag)


@triton.jit
def _erfexpm1_fused_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    e = _expm1(x)
    r = _erf(e)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _erfexpm1_fused_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
