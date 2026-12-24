import torch
import triton
import triton.language as tl


@triton.jit
def _div_scale_kernel(x_ptr, dividend_ptr, divisor_ptr, out_ptr, BLOCK: tl.constexpr):
    dividend = tl.load(dividend_ptr)
    divisor = tl.load(divisor_ptr)
    scale = dividend / divisor
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, scale * x)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        x = torch.as_tensor(x)
        orig_shape = x.shape
        x = x.reshape(-1)
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _div_scale_kernel[grid](
            x, self.dividend, self.divisor, out, BLOCK=BLOCK
        )
        return out.reshape(orig_shape)
