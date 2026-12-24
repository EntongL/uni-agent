import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t = 1.0 - x * x
    # minimax polynomial for acos(x) = pi/2 * t^0.5 * P(t), t = 1 - x^2
    p = (
        0.0030936368
        + t * (
            -0.0415838404
            + t * (
                0.3690233487
                + t * (
                    -2.0362069613
                    + t * (
                        6.0097502961
                        + t * (
                            -11.5698802759
                            + t * (
                                12.4372053927
                                + t * (
                                    -6.7462490420
                                    + t * 1.6883244825
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    y = 1.57079632679489661923 * tl.sqrt(t) * p
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
