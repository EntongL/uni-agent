import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_fill_kernel(x_ptr, out_ptr, n_elements, divide_by, mask_value,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    dv = divide_by.to(tl.float32)
    mv = mask_value.to(tl.float32)
    # torch.remainder(float): fmod semantics (sign follows dividend)
    xf = x.to(tl.float32)
    r = tl.fmod(xf, dv)
    # torch.remainder for positive divisor matches fmod when dividend >= 0,
    # but reference uses remainder (mathematical mod): adjust for negatives.
    r = r + tl.where((r < 0) & (dv > 0), dv, tl.where((r > 0) & (dv < 0), dv, 0.0))
    eq = (r == mv)
    out = tl.where(eq, tl.zeros((), dtype=xf.dtype), r)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_eq_fill_kernel[grid](x, out, n,
                                  torch.tensor(self.divide_by, dtype=x.dtype),
                                  torch.tensor(self.mask_value, dtype=x.dtype),
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
