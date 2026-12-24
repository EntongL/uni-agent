import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference Model.forward):
#   x = torch.remainder(x, divisor)          # x - divisor * floor(x / divisor)
#   x = torch.bernoulli(x * probability)     # per-elem Bernoulli(p), p in [0,1]
#   return x
#
# torch.remainder(a, b) == a - b * floor(a / b)   (sign follows divisor b)
# torch.bernoulli(p)   == 1 with prob p, else 0    (sampled from U(0,1) < p)
# The sampling is the only stochastic piece; everything else is deterministic.
# ---------------------------------------------------------------------------


@triton.jit
def _rn_rember_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    divisor,
    probability,
    rng_seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)

    # torch.remainder(x, divisor) = x - divisor * floor(x / divisor)
    q = tl.floor(x / divisor)
    rem = x - divisor * q

    # effective bernoulli probability p = rem * probability
    p = rem * probability

    # per-element unique Philox offsets -> statistically independent U(0,1)
    # lane id folded into a stable int32 offset stream
    lane = tl.arange(0, BLOCK_SIZE)
    offs_int32 = (pid * BLOCK_SIZE + lane).to(tl.int32)
    u = tl.rand(rng_seed, offs_int32)  # U(0,1) float32, same block shape

    # Bernoulli sample: 1 where u < p else 0.  p == 0 -> always 0 (matches torch).
    bit = (u < p).to(tl.float32)

    # reference returns float32 for a float32 input
    bit = bit.to(x.dtype)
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

        # Deterministic scalar seed derived from tensor identity-independent
        # data so repeated calls with the same logical element positions draw a
        # stable per-position stream. tl.rand only needs a scalar seed + offset.
        rng_seed = 0x12345678

        # Elementwise 1-D over flattened storage. Canonical cdiv grid (NOT min()).
        # Keep grid bounded: for very large tensors use a fixed 256-program grid
        # that loops tiles; for the common/moderate case a direct cdiv grid.
        BLOCK_SIZE = 128
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if n_blocks <= 256:
            grid = (n_blocks,)
            _rn_rember_kernel[grid](
                xf, of, n_elements,
                self.divisor, self.probability,
                rng_seed,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            # Large elementwise tensor: fixed 256 programs, loop tiles.
            _rn_rember_loop_kernel[(256,)](
                xf, of, n_elements,
                self.divisor, self.probability,
                rng_seed,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out


@triton.jit
def _rn_rember_loop_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    divisor,
    probability,
    rng_seed,
    BLOCK_SIZE: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    offs_block = tl.arange(0, BLOCK_SIZE)
    for block_start in tl.range(start_pid, n_elements, num_pid * BLOCK_SIZE):
        offs = block_start + offs_block
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        q = tl.floor(x / divisor)
        rem = x - divisor * q
        p = rem * probability
        offs_int32 = offs.to(tl.int32)
        u = tl.rand(rng_seed, offs_int32)
        bit = (u < p).to(tl.float32).to(x.dtype)
        tl.store(out_ptr + offs, bit, mask=mask)
