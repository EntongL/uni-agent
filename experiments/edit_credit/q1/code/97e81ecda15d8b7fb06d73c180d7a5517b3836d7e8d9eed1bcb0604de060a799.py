import torch
import triton
import triton.language as tl


# torch.deg2rad(v) == v * (180/pi) in fp32; 0.01745329238095528 is exactly the
# fp32 nearest to pi/180, so the fp32 multiply reproduces torch.deg2rad bit-for-bit.
_DEG2RAD = 0.01745329238095528


@triton.jit
def _min_finalize(X, OUT, N, RATIO, BLOCK_SIZE: tl.constexpr):
    # Exact IEEE minimum over the contiguous flattened input, then deg2rad/min ratio.
    # For the single-block case (N <= BLOCK_SIZE, one program) tl.min is the fixed
    # warp tree reduction torch.min uses, so the min is bit-identical to torch.min
    # for finite fp32 input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    mn = tl.min(x, 0)
    rad = mn * _DEG2RAD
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
    # Global min over the per-program partials, then deg2rad(...) / reduction_ratio.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPART
    m = tl.load(P + offs, mask=mask, other=float("inf"))
    mn = tl.min(m, 0)
    rad = mn * _DEG2RAD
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
        # reduction_ratio arrives as an int (5.0); pass it to Triton as an
        # explicitly fp32-dtype'd 0-dim tensor arg so pointer/scalar dtypes agree.
        ratio = torch.full_like(x, float(self.reduction_ratio)).to(torch.float32)
        if n == 0:
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)

        out = torch.empty((), device=dev, dtype=torch.float32)
        if n <= 1024:
            # One program: bit-exact min + finalize fused into a single launch.
            _min_finalize[(1,)](flat, out, n, ratio, BLOCK_SIZE=1024)
        else:
            # General fallback (still fully in Triton).
            BLOCK = 1024
            nprog = triton.cdiv(n, BLOCK)
            part = torch.empty(nprog, device=dev, dtype=torch.float32)
            _partial_min[(nprog,)](flat, part, n, BLOCK_SIZE=BLOCK)
            _finalize[(1,)](part, out, nprog, ratio, BLOCK_SIZE=1024)
        return out
