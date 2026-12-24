import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(X, Bias, Out,
                      N, numel,
                      BLOCK_SIZE: tl.constexpr):
    # One program per flat row-major tile of the (M, N) output tensor.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    # flat offset -> feature (col) index; col selects the broadcast bias elem
    col = offs % N

    xv = tl.load(X + offs, mask=mask)
    bval = tl.load(Bias + col, mask=mask)
    y = xv + bval
    y = tl.maximum(y, tl.zeros_like(y))  # ReLU

    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        # Mirror the reference parameter initialisation exactly so that, under
        # the harness seeding/state-sync scheme, candidate weights match golden.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        numel = x.numel()
        N = x.shape[-1]
        BLOCK_SIZE = 1024
        out = torch.empty_like(x)
        total_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        _bias_relu_kernel[(total_blocks,)](
            x, self.bias, out, N, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
