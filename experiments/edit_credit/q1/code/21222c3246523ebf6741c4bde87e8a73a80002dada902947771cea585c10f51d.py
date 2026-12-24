import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(x_ptr, y_ptr, out_logical_ptr, out_pow_ptr,
                            n_elements, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    logical = tl.logical_and(x > 0, y < in_features).to(tl.float32)
    tl.store(out_logical_ptr + offs, logical, mask=mask)
    pow_out = tl.math.pow(x, 2) + tl.math.pow(y, 2)
    tl.store(out_pow_ptr + offs, pow_out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out_logical = torch.empty_like(x)
        out_pow = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _pow_logical_and_kernel[grid](
            x, y, out_logical, out_pow, n_elements, self.in_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_logical, out_pow
