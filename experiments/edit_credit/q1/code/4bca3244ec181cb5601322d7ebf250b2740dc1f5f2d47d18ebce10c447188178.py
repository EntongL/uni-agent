import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, n_elements, last_dim, power,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # map flat index to row/col on the last (square) dim
    col = offs % last_dim
    row = offs // last_dim
    keep = (col >= row) & mask
    x = tl.where(keep, x, 0.0)
    # pow(x, power) = exp(power * log(x)); guard log for x<=0 (->0)
    logx = tl.where(x > 0.0, tl.log(x), 0.0)
    y = tl.exp(power * logx)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.input_size = input_size
        self.power = power

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        last_dim = x.shape[-1]
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _triu_pow_kernel[grid](x, out, n_elements, last_dim, self.power, BLOCK=BLOCK)
        return out
