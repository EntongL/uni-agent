import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ac = libdevice.acos(x)
    isnan = libdevice.isnan(ac).to(tl.int1)
    tl.store(Y + offsets, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
