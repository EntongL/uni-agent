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
    xb = tl.cast(xf, tl.int32, bitcast=True)
    em = xb & 0x7FFFFFFF
    d = em - 2139095040  # 0x7F800000 ; d==0 iff exponent==0x7F8 and mantissa==0, i.e. +-inf
    s = d | (0 - d)
    negflag = s >> 31  # 0 if d==0, -1 if d!=0
    out = 1 + negflag  # 1 for inf, 0 otherwise
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        xf = x.to(torch.float32)
        y8 = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](xf, y8, N, BLOCK_SIZE=BLOCK_SIZE)
        return y8.view(torch.bool)
