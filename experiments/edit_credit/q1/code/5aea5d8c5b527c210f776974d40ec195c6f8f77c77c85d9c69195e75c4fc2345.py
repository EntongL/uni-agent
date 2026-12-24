import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask)
    xb = tl.cast(xf, tl.uint32, bitcast=True)
    # inf bit pattern: exponent field == 0x7F800000, mantissa == 0
    expmant = xb & 0x7FFFFFFF
    # d is 0 only when value is +-inf ; otherwise nonzero (may be +/-)
    d = expmant - 0x7F800000
    # magnitude of d as float; 0 for inf, >0 otherwise
    # use square to make sign-free then scale so nonzero becomes large
    di = tl.cast(d, tl.float32)
    mag = di * di  # 0 for inf, >=1 for anything else (d is integer-valued)
    # map: mag==0 -> 1.0 ; mag>0 -> 0.0  using only arithmetic
    # 1/(1+mag) gives 1 for mag=0, <1 for mag>0 ; threshold-free final via pow
    inv = 1.0 / (1.0 + mag)
    # inf -> inv==1 ; else inv in (0,1] ; convert to 0/1 by rounding after scaling
    out = (inv * 1e9) * (1.0 / 1e9)  # no-op keep float
    tl.store(Y + offs, inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        xf = x.to(torch.float32)
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](xf, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y > 0.5
