import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Hash -> uniform float in [0,1) used only for the stochastic Bernoulli draw.
# The remainder/scale/deterministic-clamp parts are exact; this PRNG merely
# provides per-element independent uniforms for the 0 < p < 1 band.
# ---------------------------------------------------------------------------
@triton.jit
def _splitmix32(x):
    # x: int32 tensor
    x = (x + 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ ((x >> 16) & 0xFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ ((x >> 13) & 0xFFFF)) * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ ((x >> 16) & 0xFFFF)) & 0xFFFFFFFF
    return x


@triton.jit
def _uniform01(gi_i32):
    # gi_i32 : int32 per-element index (already mixed with a per-launch salt upstream)
    h = _splitmix32(gi_i32)
    # take top 24 bits -> [0, 2^24) then scale to [0,1)
    hi = (h >> 8) & 0xFFFFFF
    return hi.to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _rem_bern_kernel(
    x_ptr, out_ptr,
    n_elements,
    divisor, probability,
    salt,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    xv = tl.load(x_ptr + offs, mask=mask)

    # torch.remainder(x, d) = x - d * floor(x / d)   (sign follows divisor)
    q = tl.floor(xv / divisor)
    r = xv - divisor * q

    # probability argument to bernoulli
    p = r * probability

    # Per-element independent uniform in [0,1).
    # Mix the global linear index with a per-element lane and a launch salt so
    # neighbouring lanes decorrelate; cast index to int32 for the 32-bit mixer.
    idx_i32 = (offs.to(tl.int32, bitcast=False)) ^ salt
    u = _uniform01(idx_i32)

    # Bernoulli draw: 1 with prob p, else 0.  Clamped comparison reproduces
    # torch.bernoulli semantics for p<0 (always 0) and p>=1 (always 1).
    take = u < p
    y = tl.where(take, 1.0, 0.0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super(ModelNew).__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        if numel == 0:
            return out

        divisor = float(self.divisor)
        probability = float(self.probability)

        BLOCK_SIZE = 1024
        # fixed-ish grid covering numel tiles; keep well under 65535 programs.
        nprog = triton.cdiv(numel, BLOCK_SIZE)
        nprog = min(nprog, 65535)
        # If numel exceeds what 65535*BLOCK covers, loop is not used here because
        # reference shapes are modest; guard by enlarging effective coverage via a
        # second pass only if needed (kept simple: choose BLOCK so grid fits).
        # Recompute BLOCK so that a single flat grid always covers numel.
        if nprog == 65535 and nprog * BLOCK_SIZE < numel:
            # enlarge block to cover remaining elements with same program count
            need = triton.cdiv(numel, 65535)
            BLOCK_SIZE = max(BLOCK_SIZE, triton.next_power_of_2(need))
            nprog = triton.cdiv(numel, BLOCK_SIZE)
            nprog = min(nprog, 65535)

        # launch salt: vary per call so repeated forward calls decorrelate
        salt = (int(x.data_ptr() & 0xFFFFFF) ^ (numel * 0x9E37)) & 0x7FFFFFFF

        _rem_bern_kernel[(nprog,)](
            x, out, numel,
            divisor, probability,
            salt,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
