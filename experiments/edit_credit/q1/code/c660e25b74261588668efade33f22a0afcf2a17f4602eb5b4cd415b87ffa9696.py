import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_bernoulli_kernel(
    X_ptr, OUT_ptr,
    divisor, probability,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # torch.remainder(x, divisor) = x - divisor * floor(x / divisor)
    q = tl.floor(x / divisor)
    r = x - divisor * q

    # p = r * probability, clamp to [0, 1] for safety
    p = r * probability
    p = tl.maximum(tl.minimum(p, 1.0), 0.0)

    # Pseudo-random in [0,1) using a simple hash of the index
    # Use a multiplicative hash to generate uniform-ish values
    idx = offsets.to(tl.int64)
    # Mix bits
    h = idx * 6364136223846793005
    h = (h ^ (h >> 32)) * 1442695040888963407
    h = h ^ (h >> 32)
    # Convert to [0, 1)
    u = (h & 0xFFFFFFFF).to(tl.float32) / 4294967296.0

    out = tl.where(u < p, 1.0, 0.0).to(x.dtype)

    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super(ModelNew, self).__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_bernoulli_kernel[grid](
            x, out,
            self.divisor, self.probability,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
