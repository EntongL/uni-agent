import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(X, Bias, Out,
                      M, N, numel,
                      BLOCK_SIZE: tl.constexpr):
    # One program per flat row-major tile of the (M, N) output tensor.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    # flat offset -> (row, col); col index selects the broadcast bias element
    row = offs // N
    col = offs - row * N

    xv = tl.load(X + offs, mask=mask)
    bval = tl.load(Bias + col, mask=mask)
    y = xv + bval
    y = tl.maximum(y, 0.0)  # ReLU

    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.empty(bias_shape))

    def forward(self, x):
        M, N = x.shape
        numel = M * N
        BLOCK_SIZE = 1024
        out = torch.empty_like(x)
        total_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        _bias_relu_kernel[(total_blocks,)](
            x, self.bias, out, M, N, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
