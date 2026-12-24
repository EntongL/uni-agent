import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_bernoulli_kernel(x_ptr, out_ptr, divisor, probability, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder: r = x - divisor * floor(x / divisor)
    # For positive x and positive divisor, this is the same as x % divisor
    quotient = tl.math.floor(x / divisor)
    result = x - divisor * quotient
    # Apply bernoulli: result is 1 with probability (result * probability), 0 otherwise
    prob = result * probability
    # Generate random number and compare
    rand = tl.rand(offs)
    bernoulli_result = tl.where(rand < prob, 1.0, 0.0)
    tl.store(out_ptr + offs, bernoulli_result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super(ModelNew, self).__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 16
        grid = (triton.cdiv(N, BLOCK),)
        _remainder_bernoulli_kernel[grid](x, out, self.divisor, self.probability, N, BLOCK=BLOCK)
        return out
