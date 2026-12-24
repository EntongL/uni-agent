import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_mul_kernel(X, Y, OUT, total_elements, in_features,
                        BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    mn = tl.minimum(x, y)
    res = mn * in_features
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 64
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _minimum_mul_kernel[grid](x, y, out, total_elements,
                                  self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
