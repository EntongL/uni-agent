import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(
    x_ptr, y_ptr, z_ptr, out_ptr, limit_ptr, value_ptr, n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    limit = tl.load(limit_ptr)
    value = tl.load(value_ptr)
    for off in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        z = tl.load(z_ptr + idx, mask=mask)
        # Hypothesis: the clip operand is the third input (z), and z also
        # multiplies the clipped value: out = x + value * min(z, limit) * z
        zc = tl.minimum(z, limit)
        out = x + value * zc * z
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = limit
        self.value = value
        self.alpha = alpha
        self._limit_t = None
        self._value_t = None

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        if self._limit_t is None or self._limit_t.device != x.device:
            self._limit_t = torch.tensor(float(self.limit), device=x.device)
            self._value_t = torch.tensor(float(self.value), device=x.device)
        _clip_addcmul_kernel[grid](
            x, y, z, out, self._limit_t, self._value_t, n_elements,
            BLOCK=BLOCK,
        )
        return out
