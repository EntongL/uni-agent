import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_mul_kernel(X, Y, OUT, total_elements, scale, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < total_elements
    block_ptr_x = X + block_offset
    block_ptr_y = Y + block_offset
    block_x = tl.load(block_ptr_x, mask=block_mask)
    block_y = tl.load(block_ptr_y, mask=block_mask)
    min_x_y = tl.minimum(block_x, block_y)
    tl.store(OUT + block_offset, min_x_y * scale, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _minimum_mul_kernel[grid](x, y, out, total_elements, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
