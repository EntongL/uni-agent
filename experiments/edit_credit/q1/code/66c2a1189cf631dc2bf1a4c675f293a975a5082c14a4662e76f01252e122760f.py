import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor,
                    n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise: out[i] = (fmod(x[i], dividend) >= divisor)
    # dividend / divisor are Python ints from get_init_inputs -> passed as
    # fp32 scalars; cast to fp32 so the fmod/divide are computed in fp32 to
    # match torch.fmod / torch.ge on the float32 input.
    dividend_f = dividend.to(tl.float32)
    divisor_f = divisor.to(tl.float32)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = x - dividend_f * tl.floor(x / dividend_f)
    res = r >= divisor_f
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
