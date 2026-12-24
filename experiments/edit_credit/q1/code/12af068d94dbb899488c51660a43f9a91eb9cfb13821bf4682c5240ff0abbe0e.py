import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, min_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    min_value = tl.load(min_ptr)
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = libdevice.acos(x)
    y = tl.maximum(y, min_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, min_value=None):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x, min_value=None):
        if min_value is None:
            min_value = self.min_value
        if min_value is None:
            min_value = -1.0
        if isinstance(min_value, torch.Tensor):
            min_tensor = min_value.reshape(1)
        else:
            min_tensor = torch.tensor(float(min_value), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, min_tensor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
