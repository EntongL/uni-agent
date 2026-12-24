import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n,
                          limit, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    z = tl.load(z_ptr + offs, mask=mask)
    x = tl.minimum(x, limit)
    res = y + value * x * z
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = limit
        self.value = value
        self.alpha = alpha

    def _as_tensor(self, t):
        if isinstance(t, (list, tuple)):
            return torch.stack([torch.as_tensor(e) for e in t])
        return torch.as_tensor(t)

    def forward(self, x, y, z):
        x = self._as_tensor(x)
        y = self._as_tensor(y)
        z = self._as_tensor(z)
        out = torch.empty_like(y)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _clip_addcmul_kernel[grid](
            x, y, z, out, n,
            self.limit, self.value,
            BLOCK=BLOCK,
        )
        return out
