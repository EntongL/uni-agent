import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nz_sigmoid_elementwise(
    x_ptr,
    out_ptr,
    n_elements,
    use_sigmoid,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    if use_sigmoid:
        sig = tl.sigmoid(x)
        res = tl.where(x != 0, sig, x)
    else:
        res = x
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n_elements = xc.numel()
        BLOCK_SIZE: tl.constexpr = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _nz_sigmoid_elementwise[grid](xc, out, n_elements, self.use_sigmoid, BLOCK_SIZE=BLOCK_SIZE)
        return out
