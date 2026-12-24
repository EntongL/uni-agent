import torch
import triton
import triton.language as tl


@triton.jit
def _floor_div_kernel(x_ptr, out_ptr, n_elements, in_features,
                      BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    x = tl.floor(x)
    y = x / in_features
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_div_kernel[grid](x, out, n_elements, self.in_features,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
