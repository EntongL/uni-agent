import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_mul_kernel(X, Y, OUT, in_features, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    y = tl.load(Y + block_off, mask=block_mask)
    mn = tl.minimum(x, y)
    res = mn * in_features
    tl.store(OUT + block_off, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _minimum_mul_kernel[grid](x, y, out, self.in_features, n_elements,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
