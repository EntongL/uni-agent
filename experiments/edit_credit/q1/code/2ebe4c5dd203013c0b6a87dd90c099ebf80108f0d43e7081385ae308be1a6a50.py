import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_erf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # sign(x) in {-1,0,1}; erf is odd so erf(sign(x)) == sign(x) * erf(1)
    pos = (x > 0).to(x.dtype)
    neg = (x < 0).to(x.dtype)
    s = pos - neg
    y = s * 0.8427007929497149
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_erf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
