import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    r = tl.where(b < 0, -a - b * tl.floor(-a / b), a - b * tl.floor(a / b))
    tl.store(out_ptr + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        numel = self.dividend.numel()
        out = torch.empty(self.dividend.shape, device=self.dividend.device,
                          dtype=self.dividend.dtype)
        BS = 8192
        _remainder_kernel[(numel // BS,)](self.dividend, self.divisor, out,
                                          BLOCK_SIZE=BS)
        eq = (out == self.result).to(torch.uint8).sum()
        return out, bool(eq.item() == 0)
