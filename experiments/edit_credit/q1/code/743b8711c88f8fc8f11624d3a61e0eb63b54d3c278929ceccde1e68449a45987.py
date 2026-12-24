import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    xn = -x
    r = (xn != xn).to(tl.int8)
    tl.store(out_ptr + offs, r, mask=mask)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 1024
        grid = (_ceil_div(n, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape).bool()
