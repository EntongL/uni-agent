import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(x_ptr, out_ptr, mask_value,
                                    s0, s1, s2, s3,
                                    d0, d1, d2, d3,
                                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n0 = pid // (d1 * d2 * d3)
    rem = pid % (d1 * d2 * d3)
    n1 = rem // (d2 * d3)
    rem = rem % (d2 * d3)
    n2 = rem // d3
    n3 = rem % d3
    x_off = n0 * s0 + n1 * s1 + n2 * s2
    o_off = n0 * (d1 * d2 * d3) + n1 * (d2 * d3) + n2 * d3
    for off in range(0, d3, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < d3
        val = tl.load(x_ptr + x_off + idx * s3, mask=mask)
        res = tl.where(val == mask_value, 0.0, val)
        tl.store(out_ptr + o_off + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        d0, d1, d2, d3 = x.shape
        BLOCK = 256
        grid = (d0 * d1 * d2,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, self.mask_value,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            d0, d1, d2, d3, BLOCK=BLOCK,
        )
        return out
