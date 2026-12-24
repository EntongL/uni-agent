import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_f32(x, d):
    # Floating IEEE 754 remainder (same as torch.remainder for positive divisor),
    # matching fmod sign-of-remainder semantics via the standard reduction.
    return x - d * tl.floor(x / d)


@triton.jit
def _bernoulli_remainder_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    divisor,
    probability,
    BLOCK_SIZE: tl.constexpr,
    SEED_BASE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    xa = tl.load(x_ptr + offs, mask=mask)

    # remainder(x, divisor): torch.remainder semantics -> same sign as divisor.
    # divisor is positive scalar in this operator; use fmod-equivalent reduction.
    rem = _fmod_f32(xa, divisor)
    # torch.remainder adjusts by +divisor when result sign differs from divisor.
    # For positive divisor, ensure non-negative: rem in [0, divisor).
    rem = tl.where(rem < 0.0, rem + divisor, rem)

    prob = rem * probability

    # Bernoulli sampling: out = 1 if u < prob else 0, u ~ U[0,1).
    # Deterministic edge cases: prob <= 0 -> 0 ; prob >= 1 -> 1.
    # Use tl.rand for the stochastic interior so genuine sampling semantics hold.
    u = tl.rand(SEED_BASE + offs)
    sampled = (u < prob).to(xa.dtype)
    # Clamp edges exactly like a degenerate Bernoulli (avoids rand boundary noise).
    sampled = tl.where(prob <= 0.0, tl.zeros((), dtype=xa.dtype), sampled)
    sampled = tl.where(prob >= 1.0, tl.full((), 1.0, dtype=xa.dtype), sampled)

    tl.store(y_ptr + offs, sampled, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x_orig = x
        numel = x.numel()
        xf = x.contiguous().view(-1)
        y = torch.empty_like(xf)

        divisor_f = float(self.divisor)
        prob_f = float(self.probability)

        BLOCK_SIZE = 128
        # Guard against enormous grids; loop inside kernel if needed.
        max_grid = 65535
        needed = triton.cdiv(numel, BLOCK_SIZE)
        if needed <= max_grid:
            grid = (needed,)
            _bernoulli_remainder_kernel[grid](
                xf, y, numel, divisor_f, prob_f,
                BLOCK_SIZE=BLOCK_SIZE, SEED_BASE=0x12345678,
            )
        else:
            # Fixed large-program loop path for very large tensors.
            _bernoulli_remainder_loop_kernel[(max_grid,)](
                xf, y, numel, divisor_f, prob_f,
                BLOCK_SIZE=BLOCK_SIZE, SEED_BASE=0x87654321,
            )

        return y.view(x_orig.shape)


@triton.jit
def _bernoulli_remainder_loop_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    divisor,
    probability,
    BLOCK_SIZE: tl.constexpr,
    SEED_BASE: tl.constexpr,
):
    start_pid = tl.program_id(0)
    step = tl.num_programs(0)
    for block_start in tl.range(start_pid, n_elements, step * BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        xa = tl.load(x_ptr + offs, mask=mask)
        rem = _fmod_f32(xa, divisor)
        rem = tl.where(rem < 0.0, rem + divisor, rem)
        prob = rem * probability
        u = tl.rand(SEED_BASE + offs)
        sampled = (u < prob).to(xa.dtype)
        sampled = tl.where(prob <= 0.0, tl.zeros((), dtype=xa.dtype), sampled)
        sampled = tl.where(prob >= 1.0, tl.full((), 1.0, dtype=xa.dtype), sampled)
        tl.store(y_ptr + offs, sampled, mask=mask)
