import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


@triton.jit
def _acos_clamp_min_kernel(X, OUT, min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = libdevice.acos(x)
    y = tl.maximum(y, min_value)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x_flat, out_flat, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
