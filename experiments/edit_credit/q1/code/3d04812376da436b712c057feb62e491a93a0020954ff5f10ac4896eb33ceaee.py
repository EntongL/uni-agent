import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, divisor, n_elem, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    nprog = tl.num_programs(0)
    for base in range(start, n_elem, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask)
        y = x / divisor
        tl.store(x_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        divisor = float(self.divisor)
        y = torch.empty_like(x)
        x_shape = x.shape
        n1 = self.tensor1.shape[0]
        n2 = self.tensor2.shape[0]

        # Region 1: x / divisor, placed at channel offset 0.
        if x.numel() > 0:
            tail = 1
            for s in x_shape[2:]:
                tail *= s
            n_elem = x_shape[0] * x_shape[1] * tail
            BLOCK = 1024
            grid = (256,)
            _div_kernel[grid](x, divisor, n_elem, BLOCK_SIZE=BLOCK)

        # Region 2: tensor1 expanded (batch, n1, *x.shape[2:]).
        if n1 > 0:
            t1 = self.tensor1.expand(x_shape[0], n1, *x_shape[2:])
            y[:, x_shape[1]:x_shape[1] + n1, ...] = t1

        # Region 3: tensor2 expanded (batch, n2, *x.shape[2:]).
        if n2 > 0:
            t2 = self.tensor2.expand(x_shape[0], n2, *x_shape[2:])
            y[:, x_shape[1] + n1:, ...] = t2

        return y
