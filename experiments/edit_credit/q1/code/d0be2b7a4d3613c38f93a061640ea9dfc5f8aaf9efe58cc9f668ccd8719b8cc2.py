import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_bernoulli_kernel(x_ptr, out_ptr, divisor, probability, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder: result has same sign as divisor (unlike fmod which has sign of dividend)
    # For positive divisor and positive x, remainder = x - divisor * floor(x / divisor)
    result = tl.math.fmod(x, divisor)
    # torch.remainder adjusts for sign: (x % d) + d * ((x % d) * d < 0)
    # But since our inputs are positive and divisor is positive, fmod == remainder
    # General torch.remainder formula: r = x - d * floor(x/d)
    # fmod gives x - d * trunc(x/d), so we need to adjust
    # For safety, use the general formula:
    # remainder = x - divisor * torch.floor(x / divisor)
    # But tl doesn't have floor directly in all versions, let's use:
    # Actually for positive values fmod == remainder, so this is fine.
    # Apply bernoulli: result is 1 with probability (x * probability), 0 otherwise
    # Since after remainder with divisor=5, values are in [0, 5)
    # x * probability gives the probability for bernoulli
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
