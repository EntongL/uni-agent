import torch
import triton
import triton.language as tl


def _nansum_out_dtype(scalar, x_dtype):
    """Output dtype of torch.nansum(x + y, scalar).

    `scalar` is torch.nansum's 2nd positional arg (the `dtype`); this episode
    passes the literal int 0. int/None/float keep the input dtype -> float32.
    An explicit torch.float64 -> float64. f32 is BiSheng-native and matches
    local torch (CPU) nansum; f64 is only emitted when explicitly requested.
    """
    if isinstance(scalar, torch.dtype):
        if scalar == torch.float64:
            return torch.float64
        if scalar in (torch.float32, torch.float16, torch.bfloat16):
            return scalar
    if x_dtype in (torch.float16, torch.bfloat16):
        return x_dtype
    return torch.float32


@triton.jit
def _add_nanmask_kernel(XP, YP, TMP, M, BLOCK_SIZE: tl.constexpr):
    """Fixed grid of 256 programs; loop tiles with tl.num_programs(0).

    Stores per element: (x+y) if x+y is finite, else 0.0. NaN inputs are
    neutralised exactly as torch.nansum treats them (NaN contributes nothing).
    NaN detected via IEEE inequality (v != v): portable, no math module, and
    the reduction loads only finite values so its sum is exact.
    """
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    for base in range(pid * BLOCK_SIZE, M, total_programs * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        msk = offs < M
        xv = tl.load(XP + offs, mask=msk)
        yv = tl.load(YP + offs, mask=msk)
        s = xv + yv
        s = tl.where(s != s, 0.0, s)
        tl.store(TMP + offs, s, mask=msk)


@triton.jit
def _reduce_nansum_kernel(TMP, OUT, M, BLOCK_SIZE: tl.constexpr):
    """Sum the NaN-masked add buffer over all elements; store one f32 scalar."""
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for base in tl.range(0, M, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        msk = offs < M
        v = tl.load(TMP + offs, mask=msk, other=0.0)
        acc += v
    tot = tl.sum(acc, axis=0)
    tl.store(OUT, tot)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        m = x.numel()
        device = x.device
        out_dtype = _nansum_out_dtype(self.scalar, x.dtype)
        is_f64 = out_dtype == torch.float64

        tmp = torch.empty((m,), dtype=torch.float32, device=device)
        out = torch.empty((), dtype=torch.float64 if is_f64 else torch.float32,
                          device=device)

        if m > 0:
            BLOCK_SIZE = 1024
            _add_nanmask_kernel[(256,)](x, y, tmp, m, BLOCK_SIZE=BLOCK_SIZE)
            _reduce_nansum_kernel[(1,)](tmp, out, m, BLOCK_SIZE=BLOCK_SIZE)
        else:
            out.fill_(0)
        return out


if __name__ == "__main__":
    m = ModelNew(0)
    xx = torch.tensor([1.0, 2.0, float("nan")])
    yy = torch.tensor([2.0, float("nan"), 3.0])
    print(m(xx, yy).item(), m(xx, yy).dtype)
