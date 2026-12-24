import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nz_sigmoid_kernel(Xp, Op, USE_SIGMOID, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(Xp + offs, mask=mask)
    nonzero_mask = (x != 0.0)
    if USE_SIGMOID:
        sig = tl.sigmoid(x)
        out = tl.where(nonzero_mask, sig, x)
    else:
        out = x
    tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)
        total_elements = x_contig.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _nz_sigmoid_kernel[grid](
            x_contig, out,
            self.use_sigmoid,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
