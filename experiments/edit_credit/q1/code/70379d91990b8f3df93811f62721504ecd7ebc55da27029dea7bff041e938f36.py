import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf(sign(x)) == erf(0)=0 for x==0, erf(+1)=+0.8427007929497149 for x>0,
# erf(-1)=-0.8427007929497149 for x<0. erf(1) = 2/sqrt(pi)*gamma(1,1)
_ERF1 = 0.84270079294971486934


@triton.jit
def _sign_erf_kernel(XP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    # sign(x) in {-1,0,+1}; multiply by erf(1) constant
    sgn = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    res = sgn * _ERF1
    tl.store(OP + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _sign_erf_kernel[(total_blocks,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
