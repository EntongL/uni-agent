import torch
import triton
import triton.language as tl


@triton.jit
def _eq_masked_fill_div_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    mask_value,
    div_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        is_eq = x == mask_value
        y = tl.where(is_eq, 0.0, x)
        y = y / div_value
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mask_value, div_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mask_value = mask_value
        self.div_value = div_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (256,)
        _eq_masked_fill_div_kernel[grid](
            x,
            out,
            n_elements,
            self.mask_value,
            self.div_value,
            BLOCK=BLOCK,
        )
        return out
