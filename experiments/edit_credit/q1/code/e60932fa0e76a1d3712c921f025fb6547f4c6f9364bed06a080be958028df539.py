import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(
    x_ptr, y_ptr, z_ptr, out_ptr, n_elements,
    LIMIT: tl.constexpr, VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        z = tl.load(z_ptr + idx, mask=mask)
        x = tl.minimum(x, LIMIT)
        out = y + VALUE * x * z
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = limit
        self.value = value
        self.alpha = alpha

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clip_addcmul_kernel[grid](
            x, y, z, out, n_elements,
            LIMIT=float(self.limit), VALUE=float(self.value),
            BLOCK=BLOCK,
        )
        return out
