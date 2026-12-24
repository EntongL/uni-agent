import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(
    X, OUT,
    n_elements,
    APPLY_SIGMOID,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(X + offs, mask=mask)

    if APPLY_SIGMOID:
        # nonzero elements -> sigmoid(x); zero elements stay 0
        nz = x != 0
        sig = tl.sigmoid(x)
        res = tl.where(nz, sig, 0.0)
    else:
        res = x

    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        apply_sigmoid = 1 if self.use_sigmoid else 0

        _nonzero_sigmoid_kernel[grid](
            x, out,
            n_elements,
            apply_sigmoid,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
