import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    """Elementwise op: y = sigmoid(pow(x, 2)).

    y = sigmoid(x^2) = 1 / (1 + exp(-(x*x))).
    Computed in fp32 (promote if X is half) then stored back in X's dtype, so
    the output dtype matches the input/reference dtype.

    Fixed grid of programs (chosen by the host) each loops over strided tiles
    of the flattened tensor using tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    x = tl.load(X + pid * BLOCK_SIZE).to(tl.float32)
    out = (1.0 / (1.0 + tl.exp(-(x * x)))).to(Y.dtype.element_ty)
    tl.store(Y + pid * BLOCK_SIZE, out)

    for off in range(pid * BLOCK_SIZE + BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        xv = tl.load(X + offs, mask=mask).to(tl.float32)
        outv = (1.0 / (1.0 + tl.exp(-(xv * xv)))).to(Y.dtype.element_ty)
        tl.store(Y + offs, outv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)  # same dtype and shape as the input

        BLOCK_SIZE = 128
        # Fixed grid of 256 programs; each loops tiles via tl.num_programs(0).
        grid = (256,)
        _pow_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
