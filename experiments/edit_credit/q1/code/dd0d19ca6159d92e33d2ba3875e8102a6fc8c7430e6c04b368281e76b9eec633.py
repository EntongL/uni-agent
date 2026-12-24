import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = tl.floor(x)
    m = tl.max(tl.where(mask, xf, float("-inf")))
    # single-program reduction variant: only pid 0 writes
    if pid == 0:
        tl.store(Out, m)


@triton.jit
def _floor_max_full_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    # Two-stage: each program reduces its contiguous tile to a scalar,
    # then a single combining pass. Simpler: use atomic max into Out.
    offs = tl.arange(0, BLOCK_SIZE)
    m = float("-inf")
    base0 = tl.program_id(0) * 0  # loop over all with num_programs
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    pnum = tl.program_id(0)
    total_p = tl.num_programs(0)
    for b in tl.range(pnum, num_blocks, total_p):
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=float("-inf"))
        xf = tl.floor(x)
        m = tl.maximum(m, tl.max(xf))
    tl.atomic_max(Out, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        # init out to -inf for atomic path
        out.fill_(float("-inf"))

        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(N, BLOCK_SIZE)
        # grid of programs, cap reasonably
        NUM_PROG = min(num_blocks, 256)
        NUM_PROG = max(NUM_PROG, 1)

        if N <= BLOCK_SIZE:
            _floor_max_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _floor_max_full_kernel[(NUM_PROG,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
