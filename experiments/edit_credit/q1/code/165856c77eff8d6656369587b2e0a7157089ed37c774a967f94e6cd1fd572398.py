import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    equal = (x == y).to(tl.float32)
    clamped = tl.minimum(tl.maximum(equal, 0.0), 1.0)
    tl.store(OUT + offs, clamped, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        N = x.numel()
        x3 = x.contiguous()
        y3 = y.contiguous()
        outc = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _eq_clamp_kernel[grid](x3, y3, outc, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
