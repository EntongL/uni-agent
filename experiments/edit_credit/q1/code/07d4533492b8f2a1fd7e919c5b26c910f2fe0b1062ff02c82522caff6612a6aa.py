import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_masked_fill_kernel(
    input_ptr, index_ptr, out_ptr, mask_value, index_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < index_size
    idx = tl.load(index_ptr + offs, mask=mask, other=0)
    vals = tl.load(input_ptr + idx, mask=mask, other=0.0)
    result = tl.where(vals < mask_value, 0.0, vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size, mask_value):
        super(ModelNew, self).__init__()
        self.index_size = index_size
        self.mask_value = mask_value
        self.input_tensor = nn.Parameter(torch.randn(input_size))

    def forward(self, index_tensor):
        out = torch.empty_like(index_tensor, dtype=self.input_tensor.dtype)
        index_size = index_tensor.numel()
        BLOCK = 128
        grid = (triton.cdiv(index_size, BLOCK),)
        _index_select_masked_fill_kernel[grid](
            self.input_tensor, index_tensor, out, self.mask_value, index_size,
            BLOCK=BLOCK,
        )
        return out
