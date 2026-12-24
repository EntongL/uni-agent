import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(
    x_ptr,
    y_ptr,
    N,
    use_sigmoid,
    BLOCK_SIZE: tl.constexpr,
):
    # Reference semantics (elementwise form):
    #   out = sigmoid(x) at positions where x != 0
    #   out = 0          at positions where x == 0
    # torch.nonzero keeps only non-zero elements, so a zero element is NOT
    # replaced by sigmoid(0)=0.5; it stays 0.  Reproduce that exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    nz = x != 0
    if use_sigmoid:
        # Numerically stable sigmoid: where x >= 0 -> 1/(1+exp(-x)),
        # otherwise exp(x)/(1+exp(x)).  Matches torch.sigmoid within fp32.
        pos = x >= 0
        exp_neg = tl.exp(tl.where(pos, -x, x))
        val = tl.where(pos, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))
    else:
        val = x
    y = tl.where(nz, val, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Materialize a contiguous 1D view so the kernel can address it flat.
        src = x.reshape(-1)
        if not src.is_contiguous():
            src = src.contiguous()
        N = src.numel()
        y = torch.empty_like(src)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_sigmoid_kernel[grid](src, y, N, self.use_sigmoid, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(x.shape)
