import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, y_ptr, out_ptr, n_elements, scale,
                    BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(x_ptr + block_offset, mask=block_mask)
    y = tl.load(y_ptr + block_offset, mask=block_mask)
    res = tl.minimum(x, y) * scale
    tl.store(out_ptr + block_offset, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_mul_kernel[grid](x, y, out, n_elements, self.in_features,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
