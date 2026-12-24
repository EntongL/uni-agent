import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    a = libdevice.acos(x)
    # NaN is the only value that is not equal to itself.
    res = (a != a).to(Y.dtype.element_ty)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
