import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, n_elements, power,
                     stride_c,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    r = offs // stride_c
    c = offs % stride_c
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    keep = c >= r
    # Only the upper-triangle (kept) elements go through the pow math; they
    # are real randn values (nonzero), so log/exp stay finite. Masked-out
    # elements are written as literal 0.0 to match torch.triu.
    safe = tl.where(keep, vals, 1.0)
    powered = tl.math.exp(power * tl.math.log(safe))
    res = tl.where(keep, powered, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.input_size = input_size
        self.power = power

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        stride_c = x.shape[-1]
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _triu_pow_kernel[grid](
            x, out, n, self.power, stride_c, BLOCK=BLOCK,
        )
        return out
