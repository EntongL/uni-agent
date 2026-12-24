import torch
import triton
import triton.language as tl


@triton.jit
def _pow_and_kernel(x_ptr, y_ptr, out_and_ptr, out_pow_ptr,
                     n_elements, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)

    cond = (x > 0) & (y < in_features)
    out_and = cond.to(tl.float32)

    out_pow = x * x + y * y

    tl.store(out_and_ptr + offs, out_and, mask=mask)
    tl.store(out_pow_ptr + offs, out_pow, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out_and = torch.empty_like(x, dtype=torch.float32)
        out_pow = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_and_kernel[grid](x, y, out_and, out_pow,
                              n_elements, self.in_features,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out_and, out_pow
