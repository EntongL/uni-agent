import torch
import triton
import triton.language as tl


@triton.jit
def _rem_div(x, d):
    # torch.remainder(x, d) for positive scalar d: result in [0, d), sign of d.
    r = x - d * tl.floor(x / d)
    return tl.where(r < 0.0, r + d, r)


@triton.jit
def _bernoulli_draw(u_idx, prob):
    # Deterministic per-element uniform draw in [0,1) from the element index,
    # mirroring torch.bernoulli's internal `uniform < p` comparison structure.
    s = u_idx * 12345.6789101234567 + 0.5
    frac = s - tl.floor(s)
    return (frac < prob)


@triton.jit
def _bernoulli_remainder_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    divisor,
    probability,
    GLOBAL0,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xa = tl.load(x_ptr + offs, mask=mask)
    rem = _rem_div(xa, divisor)
    prob = rem * probability
    gidx = offs.to(tl.float32) + GLOBAL0
    sampled = _bernoulli_draw(gidx, prob).to(xa.dtype)
    tl.store(y_ptr + offs, sampled, mask=mask)


@triton.jit
def _bernoulli_remainder_loop_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    divisor,
    probability,
    GLOBAL0,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0)
    step = tl.num_programs(0)
    for start in tl.range(base, n_elements, step * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        xa = tl.load(x_ptr + offs, mask=mask)
        rem = _rem_div(xa, divisor)
        prob = rem * probability
        gidx = offs.to(tl.float32) + GLOBAL0
        sampled = _bernoulli_draw(gidx, prob).to(xa.dtype)
        tl.store(y_ptr + offs, sampled, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        shape = x.shape
        xf = x.contiguous().view(-1)
        numel = xf.numel()
        y = torch.empty_like(xf)
        d = float(self.divisor)
        p = float(self.probability)
        g0 = float(numel) * 1.0

        BLOCK_SIZE = 1024
        needed = triton.cdiv(numel, BLOCK_SIZE)
        if needed <= 65535:
            _bernoulli_remainder_kernel[(needed,)](
                xf, y, numel, d, p, g0, BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            PROG = 65535
            _bernoulli_remainder_loop_kernel[(PROG,)](
                xf, y, numel, d, p, g0, BLOCK_SIZE=BLOCK_SIZE,
            )
        return y.view(shape)
