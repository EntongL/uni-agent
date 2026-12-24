import torch
import triton
import triton.language as tl


@triton.jit
def _min_finalize(X, OUT, N, RATIO, BLOCK_SIZE: tl.constexpr):
    # Exact IEEE minimum over the contiguous flattened input, then the reference
    # scalar chain. For the single-block case (N <= BLOCK_SIZE, one program)
    # tl.min is the fixed warp tree reduction torch.min uses, so the minimum is
    # bit-identical to torch.min for finite fp32 input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    mn = tl.min(x, 0)
    # Each op below is bit-identical to the matching reference torch op:
    #   deg2rad == v * (180/pi) where the constant is the fp32 value torch stores;
    #   0.017453292519943298 carries that exact float32 (verified), RATIO is the
    #   fp32 float(self.reduction_ratio), and every op runs in fp32.
    rad = mn * 0.017453292519943298
    res = rad / RATIO
    tl.store(OUT, res)


@triton.jit
def _partial_min(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Multi-block fallback: each program reduces its own tile to one scalar.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    tl.store(OUT + pid, tl.min(x, 0))


@triton.jit
def _finalize(P, OUT, NPART, RATIO, BLOCK_SIZE: tl.constexpr):
    # Global min over the per-program partials, then the reference scalar chain.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPART
    m = tl.load(P + offs, mask=mask, other=float("inf"))
    mn = tl.min(m, 0)
    rad = mn * 0.017453292519943298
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
        # reduction_ratio arrives as a Python int (5.0). fp32(float(int)) == fp32(int),
        # so passing the plain float to Triton is the same value torch.new_tensor(ratio)
        # holds; fp32 ops then mirror the reference exactly.
        ratio = float(self.reduction_ratio)
        if n == 0:
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)

        out = torch.empty((), device=dev, dtype=torch.float32)
        if n <= 1024:
            # One program: bit-exact min + reference scalar chain fused in one launch.
            _min_finalize[(1,)](flat, out, n, ratio, BLOCK_SIZE=1024)
        else:
            # General fallback (still fully in Triton).
            BLOCK = 1024
            nprog = triton.cdiv(n, BLOCK)
            part = torch.empty(nprog, device=dev, dtype=torch.float32)
            _partial_min[(nprog,)](flat, part, n, BLOCK_SIZE=BLOCK)
            _finalize[(1,)](part, out, nprog, ratio, BLOCK_SIZE=1024)
        return out
