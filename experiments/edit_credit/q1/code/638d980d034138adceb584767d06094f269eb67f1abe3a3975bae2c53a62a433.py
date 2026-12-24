import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    tl.store(OUT + pid, tl.min(x, 0))


@triton.jit
def _finalize_kernel(OUT, OUT2, M, RATIO, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    m = tl.load(OUT + offs, mask=offs < M, other=float("inf"))
    mn = tl.min(m, 0)
    # deg2rad(mn) == mn * (180/pi); divide by reduction_ratio (ratio == 5.0).
    rad = mn * (180.0 / 3.141592653589793)
    res = rad / RATIO
    if offs[0] == 0:
        tl.store(OUT2, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        dev = x.device
        x32 = x.float()
        n = x32.numel()
        out = torch.empty_like(x32)
        flat = x32.reshape(-1)
        if n == 0:
            # deg2rad(min(empty)) -> NaN, / ratio -> NaN (mirror reference)
            return torch.tensor(float("nan"), device=dev, dtype=torch.float32)
        if n <= 1024:
            BLOCK = 1024
            _min_kernel[(1,)](flat, out, n, BLOCK_SIZE=BLOCK)
            _finalize_kernel[(1,)](out, out, 1, float(self.reduction_ratio), BLOCK_SIZE=BLOCK)
            return out[0]
        BLOCK = 4096
        nprog = triton.cdiv(n, BLOCK)
        _min_kernel[(nprog,)](flat, out, n, BLOCK_SIZE=BLOCK)
        out2 = torch.empty(nprog, device=dev, dtype=torch.float32)
        _finalize_kernel[(1,)](out, out2, nprog, float(self.reduction_ratio), BLOCK_SIZE=BLOCK)
        return out2[0]
