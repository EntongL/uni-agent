import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n,
                          limit_ptr, value_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    limit = tl.load(limit_ptr).to(tl.float32)
    value = tl.load(value_ptr).to(tl.float32)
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
        self.limit = torch.tensor([float(limit)], dtype=torch.float32)
        self.value = torch.tensor([float(value)], dtype=torch.float32)
        self.alpha = alpha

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
