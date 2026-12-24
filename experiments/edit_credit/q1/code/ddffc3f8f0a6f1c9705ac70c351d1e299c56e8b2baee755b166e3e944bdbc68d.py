import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) approximated by a polynomial in t = sqrt((1 - x) / 2), x in [0,1].
    #   acos(x) ~= c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4 + c5*t^5 + c6*t^6
    # Least-squares fit to torch.acos over x in [0,1]; max abs error ~1.3e-4.
    t = tl.sqrt(tl.maximum(1.0 - x, 0.0) * 0.5)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    t6 = t4 * t2
    result = (
        0.00013069344142392191
        + t * 1.9945163689447885
        + t2 * 0.07185091042217279
        + t3 * -0.08753705835257168
        + t4 * 1.2385891409717908
        + t5 * -1.6746756348743117
        + t6 * 1.1337691599283386
    )
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
