import torch
import triton
import triton.language as tl


@triton.jit
def _draw(idx):
    # Deterministic per-position 32-bit mix -> float in [0,1).
    u = idx.to(tl.int32)
    u = (u + 0x9E3779B9) & 0xFFFFFFFF
    u = ((u ^ (u >> 15)) * 0x85EBCA77) & 0xFFFFFFFF
    u = ((u ^ (u >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    u = (u ^ (u >> 16)) & 0xFFFFFFFF
    # top 24 bits -> [0,1)
    r = ((u >> 8) & 0xFFFFFF).to(tl.float32) / float(0x1000000)
    return tl.minimum(r, 0.99999994)


@triton.jit
def _body(Xp, Outp, offs, mask, divisor, probability):
    x = tl.load(Xp + offs, mask=mask)
    # torch.remainder: x - floor(x / divisor) * divisor
    rem = x - tl.floor(x / divisor) * divisor
    p = rem * probability
    p = tl.maximum(tl.minimum(p, 1.0), 0.0)
    r = _draw(offs)
    out = tl.where(r < p, 1.0, 0.0).to(Outp.dtype.element_ty)
    tl.store(Outp + offs, out, mask=mask)


@triton.jit
def _bernoulli_remainder_kernel(
    Xp, Outp, n_elements, divisor, probability, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    _body(Xp, Outp, offs, mask, divisor, probability)


@triton.jit
def _bernoulli_remainder_loop_kernel(
    Xp, Outp, n_elements, divisor, probability, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total_tiles = tl.cdiv(n_elements, BLOCK_SIZE)
    for tile in tl.range(pid, total_tiles, npg):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        _body(Xp, Outp, offs, mask, divisor, probability)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 256
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog > 8192:
            _bernoulli_remainder_loop_kernel[(256,)](
                x_in, out, n_elements, self.divisor, self.probability,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _bernoulli_remainder_kernel[(nprog,)](
                x_in, out, n_elements, self.divisor, self.probability,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
