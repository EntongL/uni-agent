import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # Lanczos approximation for digamma, g=5, n=9
    c0 = -0.009516550165243087099527041171378346996328544169129404
    c1 = -0.000003273177238476776764956141259753669724651698526677936
    c2 = 0.000000007001678138771372969215049493087769204300851931287
    c3 = -0.0000000000113814865438960553373747919809910987704440196704
    c4 = 0.00000000000001661159064688851488927588540413465891
    c5 = -0.00000000000000002641272433348383344243240209028980
    c6 = 0.00000000000000000035729086406993809403937925494980
    c7 = -0.00000000000000000000439640356423265130220405858239
    c8 = 0.00000000000000000000000000000000000000000000000000000000

    # reflection: digamma(x) for x in (0,1): use digamma(1-x) - pi/sin(pi x)
    # but x>=1 here after abs of [-3..4] -> [1..4], so no reflection needed.
    # General: shift z = x + 5 - 1 = x + 4 so z >= 5
    z = x + 4.0
    # compute sum: 1/z + sum c_k / (z + k)
    s = 1.0 / z
    s += c0 / (z + 1.0)
    s += c1 / (z + 2.0)
    s += c2 / (z + 3.0)
    s += c3 / (z + 4.0)
    s += c4 / (z + 5.0)
    s += c5 / (z + 6.0)
    s += c6 / (z + 7.0)
    s += c7 / (z + 8.0)
    s += c8 / (z + 9.0)
    # psi(x) = psi(z) - sum_{k=0}^{4} 1/(x + k)  since z = x+4
    # psi(z) = log(z) - 0.5/z - s  ... actually psi(z) = log(z) - 0.5/z - (s - 1/z)
    # Standard: psi(z) = log(z) - 1/(2z) - sum_{k} c_k/(z+k)  where the series includes 1/z term
    # We folded 1/z into s, so: psi(z) = log(z) - 1/(2z) - (s - 1/z)
    psi_z = tl.log(z) - 0.5 / z - (s - 1.0 / z)
    # shift back: psi(x) = psi(x+4) - 1/x - 1/(x+1) - 1/(x+2) - 1/(x+3)
    result = psi_z - (1.0 / x + 1.0 / (x + 1.0) + 1.0 / (x + 2.0) + 1.0 / (x + 3.0))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
