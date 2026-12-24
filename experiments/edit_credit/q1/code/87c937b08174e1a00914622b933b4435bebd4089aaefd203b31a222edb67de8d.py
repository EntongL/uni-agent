import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(X, Y, N, DIV_VALUE, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    d = tl.full((), DIV_VALUE, dtype=tl.float32)
    q = x / d
    isnan = tl.isnan(q)
    tl.store(Y + offs, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, out, N, float(self.div_value), BLOCK_SIZE=BLOCK_SIZE)
        return out
