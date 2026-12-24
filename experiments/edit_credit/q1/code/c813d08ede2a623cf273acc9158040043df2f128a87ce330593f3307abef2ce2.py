import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n,
                          limit, value, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    z = tl.load(z_ptr + offs, mask=mask)
    x = tl.minimum(x, limit)
    out = y + value * x * z
    tl.store(out_ptr + offs, out, mask=mask)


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
        grid = ((n + BLOCK - 1) // BLOCK,)
        _clip_addcmul_kernel[grid](
            x, y, z, out, n,
            self.limit, self.value,
            BLOCK=BLOCK,
        )
        return out
