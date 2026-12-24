import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Exact IEEE minimum over the (contiguous) flattened input.
    # For the single-block case (N <= BLOCK_SIZE, one program) tl.min is the
    # fixed warp tree reduction that torch.min uses, so the result is
    # bit-identical to torch.min for finite fp32 input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    m = tl.min(x, 0)
    tl.store(OUT, m)


@triton.jit
def _partial_min_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Multi-block fallback: each program reduces its own tile to one scalar.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    tl.store(OUT + pid, tl.min(x, 0))


@triton.jit
def _finalize_kernel(P, OUT, NPART, RATIO, BLOCK_SIZE: tl.constexpr):
    # Global min over the per-program partials, then deg2rad(...) / reduction_ratio.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPART
    m = tl.load(P + offs, mask=mask, other=float("inf"))
    mn = tl.min(m, 0)
    # torch.deg2rad == value * (180/pi) computed in fp32; then fp32 divide.
    rad = mn * 0.01745329238095528
    res = rad / RATIO
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        dev = x.device
        flat = x.float().reshape(-1)
        n = flat.numel()
        ratio = torch.full((), float(self.reduction_ratio), device=dev, dtype=torch.float32)
        if n == 0:
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)

        out = torch.empty((), device=dev, dtype=torch.float32)
        if n <= 1024:
            # One program: bit-exact min, then finalize in a second launch.
            _min_kernel[(1,)](flat, out, n, BLOCK_SIZE=1024)
            _finalize_kernel[(1,)](out, out, 1, ratio, BLOCK_SIZE=1)
        else:
            # General fallback (still fully in Triton).
            BLOCK = 1024
            nprog = triton.cdiv(n, BLOCK)
            part = torch.empty(nprog, device=dev, dtype=torch.float32)
            _partial_min_kernel[(nprog,)](flat, part, n, BLOCK_SIZE=BLOCK)
            _finalize_kernel[(1,)](part, out, nprog, ratio, BLOCK_SIZE=1024)
        return out
