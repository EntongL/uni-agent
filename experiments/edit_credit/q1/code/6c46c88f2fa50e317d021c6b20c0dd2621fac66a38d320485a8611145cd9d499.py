import torch
import triton
import triton.language as tl


@triton.jit
def _amax_partial_kernel(X, OUT, N_TOTAL, BLOCK_SIZE: tl.constexpr, CHUNK: tl.constexpr):
    # OUT has one partial-max slot per program.
    pid = tl.program_id(0)
    base = pid * CHUNK
    mval = float("-inf")
    for i in tl.static_range(0, CHUNK // BLOCK_SIZE):
        offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_TOTAL
        x = tl.load(X + offs, mask=mask)
        xsq = x * x
        bm = tl.max(tl.where(mask, xsq, float("-inf")))
        mval = tl.maximum(mval, bm)
    tl.store(OUT + pid, mval)


@triton.jit
def _amax_final_kernel(PARTIAL, OUT_SCALAR, NP, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NP
    v = tl.load(PARTIAL + offs, mask=mask, other=float("-inf"))
    m = tl.max(tl.where(mask, v, float("-inf")))
    tl.store(OUT_SCALAR, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N_TOTAL = x.numel()
        dev = x.device
        dt = x.dtype

        BLOCK_SIZE = 1024
        elems_per_prog = BLOCK_SIZE * 4  # 4096 contiguous elements per program
        NP = (N_TOTAL + elems_per_prog - 1) // elems_per_prog
        NP = max(1, int(NP))
        CHUNK = elems_per_prog  # fixed chunk; masked load handles tail

        partial = torch.empty((NP,), device=dev, dtype=dt)
        out_scalar = torch.empty((), device=dev, dtype=dt)

        fbs = 16
        while fbs < NP:
            fbs *= 2

        _amax_partial_kernel[(NP,)](x, partial, N_TOTAL, BLOCK_SIZE=BLOCK_SIZE, CHUNK=CHUNK)
        _amax_final_kernel[(1,)](partial, out_scalar, NP, BLOCK_SIZE=fbs)

        return out_scalar
