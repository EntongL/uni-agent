import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(mask, x == x, True)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = float(div_value)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if n == 0:
            return y
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
