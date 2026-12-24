import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(X, Y, Z, Out, Limit, Value, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    mask = offs < N
    limit = tl.load(Limit)
    value = tl.load(Value)
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(x, limit)
    y = tl.load(Y + offs, mask=mask)
    z = tl.load(Z + offs, mask=mask)
    out = x + value * y * z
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
        limit_t = torch.tensor(self.limit, device=x.device, dtype=x.dtype)
        value_t = torch.tensor(self.value, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _clip_addcmul_kernel[grid](
            x, y, z, out, limit_t, value_t, n,
            BLOCK=BLOCK,
        )
        return out
