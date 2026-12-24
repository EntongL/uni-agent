import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n,
                          value, limit, BLOCK: tl.constexpr):
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, num * BLOCK):
        offs = off + tl.arange(0, BLOCK)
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
        BLOCK = 128
        _clip_addcmul_kernel[(256,)](
            x, y, z, out, n,
            self.value, self.limit,
            BLOCK=BLOCK,
        )
        return out
