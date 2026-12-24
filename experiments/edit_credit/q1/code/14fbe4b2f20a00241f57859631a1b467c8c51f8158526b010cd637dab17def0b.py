import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference Model.forward):
#   x = torch.remainder(x, divisor)          # x - divisor * floor(x / divisor)
#   x = torch.bernoulli(x * probability)     # per-elem Bernoulli(p), p in [0,1]
#   return x
#
# torch.remainder(a, b) == a - b * floor(a / b)   (verified equal to torch.remainder)
# torch.bernoulli(p)   == 1 with prob p else 0, sampled as (U(0,1) < p)
# Only the Bernoulli draw is stochastic; the remainder*scale pipeline is exact.
# ---------------------------------------------------------------------------


@triton.jit
def _rn_rember_fused_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    n_blocks,
    divisor,
    probability,
    rng_seed,
    BLOCK_SIZE: tl.constexpr,
):
    # Single fused elementwise kernel; exactly one launch site in forward.
    # Program axis strides BLOCK indices (persistent style) so the grid stays
    # bounded for any tensor size while every element is covered exactly once.
    start_b = tl.program_id(0)
    step_b = tl.num_programs(0)
    inner = tl.arange(0, BLOCK_SIZE)

    for b in tl.range(start_b, n_blocks, step_b):
        offs = b * BLOCK_SIZE + inner          # flattened global element index
        mask = offs < n_elements

        x = tl.load(x_ptr + offs, mask=mask)

        # torch.remainder(x, divisor) = x - divisor * floor(x / divisor)
        q = tl.floor(x / divisor)
        rem = x - divisor * q

        # effective bernoulli probability p = rem * probability
        p = rem * probability

        # per-element stable Philox stream: offset = flattened element index.
        offs_int32 = offs.to(tl.int32)
        u = tl.rand(rng_seed, offs_int32)      # U(0,1) float32, block-shaped

        # Bernoulli sample: 1 where u < p else 0.  p == 0 -> always 0 (== torch).
        bit = (u < p).to(tl.float32).to(x.dtype)

        tl.store(out_ptr + offs, bit, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x_in = x
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        if n_elements == 0:
            return out

        xf = x_in.contiguous()
        of = out.view(-1)

        # Scalar Philox seed; tl.rand derives the per-element stream from the
        # (seed, offset) pair, offset = flattened global element index.
        rng_seed = 0x9E3779B9

        BLOCK_SIZE = 128
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        # Bound the program axis: direct per-block grid while small, otherwise a
        # fixed 256-program persistent grid whose body strides block indices.
        # Exactly ONE kernel launch site below regardless of which size branch.
        if n_blocks <= 256:
            grid_size = n_blocks
        else:
            grid_size = 256

        _rn_rember_fused_kernel[(grid_size,)](
            xf, of, n_elements, n_blocks,
            self.divisor, self.probability,
            rng_seed,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
