import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # x -> float32
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    # reference:  torch.pow(x, 2)  then  nn.GELU  (default 'none' = exact erf form)
    #   GELU(t) = 0.5 * t * (1 + erf(t / sqrt(2)))
    t = x * x                                    # torch.pow(x, 2)
    S2 = 1.4142135623730951                      # sqrt(2)
    erf_t = tl.erf(t / S2)                       # exact GELU erf term, fp32
    y = 0.5 * t * (1.0 + erf_t)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
