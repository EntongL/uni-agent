import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(X, Y, Z, Out, N, limit, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    z = tl.load(Z + offs, mask=mask)
    xc = tl.minimum(x, limit)
    res = y + value * xc * z
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = limit
        self.value = value
        self.alpha = alpha

    def forward(self, x, y, z):
        out = torch.empty_like(y)
        n = y.numel()
        block = 1024
        grid = (int(triton.cdiv(n, block)),)
        _clip_addcmul_kernel[grid](
            x, y, z, out, n,
            self.limit, self.value,
            BLOCK=block,
        )
        return out
