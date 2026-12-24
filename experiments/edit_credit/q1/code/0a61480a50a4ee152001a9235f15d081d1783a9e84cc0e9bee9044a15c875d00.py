import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(X, Y, Z, Out, N, limit, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, N, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.load(Y + offs, mask=mask, other=0.0)
        z = tl.load(Z + offs, mask=mask, other=0.0)
        xc = tl.minimum(x, limit)
        out = xc + value * y * z
        tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = float(limit)
        self.value = float(value)
        self.alpha = float(alpha)

    def forward(self, x, y, z):
        out = torch.empty_like(y)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clip_addcmul_kernel[grid](
            x, y, z, out, n, self.limit, self.value,
            BLOCK=BLOCK,
        )
        return out
