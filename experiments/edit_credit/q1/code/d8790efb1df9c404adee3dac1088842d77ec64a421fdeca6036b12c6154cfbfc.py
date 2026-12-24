import torch
import triton
import triton.language as tl


# Signed-int32 two's-complement forms of the mix constants so every hash op stays in
# the int32 domain (no promotion to int64 lowering that overflowed last attempt).
_C_A = -1640531527   # 0x9E3779B9
_C_B = -2048144777   # 0x85EBCA77
_C_C = -1028477387   # 0xC2B2AE35


@triton.jit
def _rand_uniform_from_index(idx32):
    # Deterministic per-element pseudo-random value in [0,1) via a 32-bit mul-xor hash.
    # All integer ops wrap in int32 (Triton modular arithmetic).
    h = idx32 + (-1640531527)
    h = (h ^ (h >> 15))
    h = h * (-2048144777)
    h = (h ^ (h >> 13))
    h = h * (-1028477387)
    h = (h ^ (h >> 16))
    # take top 16 bits -> [0,1)
    ui = ((h >> 16) & 65535).to(tl.int32)
    return (ui.to(tl.float32) + 0.5) / 65536.0


@triton.jit
def _remainder_bernoulli_kernel(X, OUT, n_elements, divisor, probability, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    df = divisor
    pf = probability
    # torch.remainder definition: x - floor(x / d) * d
    q = tl.floor(xf / df)
    rem = xf - q * df
    rem = rem + 0.0  # normalize -0.0
    scaled = rem * pf
    # bernoulli(p): draw u in [0,1); out = 1 if u < p else 0. Clamp p to [0,1].
    pc = tl.minimum(tl.maximum(scaled, 0.0), 1.0)
    u = _rand_uniform_from_index(offsets.to(tl.int32))
    bit = (u < pc).to(tl.float32)
    tl.store(OUT + offsets, bit, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x_in = x
        out = torch.empty_like(x_in, dtype=torch.float32)
        n_elements = x_in.numel()
        if n_elements == 0:
            return out
        xf = x_in.contiguous()
        of = out.view(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_bernoulli_kernel[grid](
            xf, of, n_elements,
            float(self.divisor), float(self.probability),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x_in.shape)
