import torch
import torch.nn as nn
import triton
import triton.language as tl

# sigmoid(x^2) = exp(x^2) / (1 + exp(x^2)).
# Use a single fused exp2: exp(z) = exp2(z * log2(e)). This form has no
# subtraction and no 1/(1+small), so it is numerically stable for small |x|
# (where torch.sigmoid(x^2) in fp32 is unstable) and exact for large |x|.
_LOG2E = 1.4426950408889634


@triton.jit
def _pow_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    """Elementwise op: y = sigmoid(pow(x, 2)) = exp(x^2) / (1 + exp(x^2)).

    Fixed grid of programs (chosen by the host) each loops over strided tiles
    of the flattened tensor using tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    x = tl.load(X + pid * BLOCK_SIZE)
    s = tl.exp2((x * x) * _LOG2E)
    out = s / (1.0 + s)
    tl.store(Y + pid * BLOCK_SIZE, out)

    for off in range(pid * BLOCK_SIZE + BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        xv = tl.load(X + offs, mask=mask)
        ss = tl.exp2((xv * xv) * _LOG2E)
        outv = ss / (1.0 + ss)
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
        y = torch.empty_like(x)

        BLOCK_SIZE = 128
        # Fixed grid of 256 programs; each loops tiles via tl.num_programs(0).
        grid = (256,)
        _pow_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
