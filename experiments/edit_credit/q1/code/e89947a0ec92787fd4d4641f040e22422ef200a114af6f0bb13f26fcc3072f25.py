import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(X, Y, Z, Out, N, limit, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    z = tl.load(Z + offs, mask=mask)
    x = tl.minimum(x, limit)
    res = x + value * (y * z)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = limit
        self.value = value
        self.alpha = alpha

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _clip_addcmul_kernel[grid](
            x, y, z, out, N,
            self.limit, self.value,
            BLOCK=BLOCK,
        )
        return out
