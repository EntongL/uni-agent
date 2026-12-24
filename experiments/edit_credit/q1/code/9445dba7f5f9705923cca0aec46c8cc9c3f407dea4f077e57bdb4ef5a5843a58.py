import torch
import triton
import triton.language as tl


@triton.jit
def _masked_fill_div_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    mask_value,
    div_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        is_mask = tl.where(x == mask_value, 1.0, 0.0)
        x = tl.where(is_mask == 1.0, 0.0, x)
        y = x / div_value
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mask_value, div_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (256,)
        _masked_fill_div_kernel[grid](
            x,
            out,
            n_elements,
            self.mask_value,
            self.div_value,
            BLOCK=BLOCK,
        )
        return out
