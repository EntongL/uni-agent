import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf(1) constant computed in double precision host-side for accuracy reference.
_ERF1 = float(torch.erf(torch.tensor(1.0, dtype=torch.float64)).item())


@triton.jit
def _sign_erf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    sgn = tl.sign(x)
    # erf(sgn): sgn in {-1, 0, 1}. erf(0)=0, erf(+-1)=+-ERF1.
    # Use where to avoid relying on fp erf of exact +-1 matching host double-derived const.
    ERF1c = 0.84270079294971486934  # erf(1) high-precision literal
    pos = (sgn > 0).to(tl.float32)
    neg = (sgn < 0).to(tl.float32)
    out = pos * ERF1c - neg * ERF1c
    tl.store(Y + block_off, out, mask=block_mask)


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
