import torch
import triton
import triton.language as tl


@triton.jit
def _eq_masked_fill_div_kernel(x_ptr, out_ptr, mask_value, div_value, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        m = idx < n
        x = tl.load(x_ptr + idx, mask=m, other=0.0)
        eq = x == mask_value
        x = tl.where(eq, 0.0, x)
        y = x / div_value
        tl.store(out_ptr + idx, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mask_value, div_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value
        self.div_value = div_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _eq_masked_fill_div_kernel[grid](
            x, out, self.mask_value, self.div_value, n, BLOCK=BLOCK
        )
        return out
