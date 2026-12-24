import torch
import triton
import triton.language as tl


@triton.jit
def _isqrt(x):
    # x >= 0, int32. Exact floor(sqrt(x)) via Newton + bounded correction.
    c = tl.where(x >= 1 << 31, 31, 0)
    c = tl.where(x >= 1 << 24, 24, c)
    c = tl.where(x >= 1 << 20, 20, c)
    c = tl.where(x >= 1 << 16, 16, c)
    c = tl.where(x >= 1 << 12, 12, c)
    c = tl.where(x >= 1 << 8, 8, c)
    c = tl.where(x >= 1 << 4, 4, c)
    c = tl.where(x >= 1 << 2, 2, c)
    c = tl.where(x >= 1 << 1, 1, c)
    est = 1 << ((c + 1) // 2)
    est = tl.where(est > 0, est, 1)
    for _ in range(0, 6):
        est = (est + x // est) // 2
    est = tl.maximum(est, 1)
    est = tl.where(est * est > x, est - 1, est)
    est = tl.where(est * est > x, est - 1, est)
    est = tl.where(est * est > x, est - 1, est)
    est = tl.where(est * est > x, est - 1, est)
    est = tl.where((est + 1) * (est + 1) <= x, est + 1, est)
    est = tl.where((est + 1) * (est + 1) <= x, est + 1, est)
    return est


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = e < N * (N + 1) // 2

    # exact row index r such that (N-r)(N-r+1)/2 <= e < (N-(r+1))(N-(r+1)+1)/2
    s = _isqrt(8 * e + 1)
    r = N - ((s - 1) // 2)
    r = tl.where(mask, r, 0)
    r = tl.maximum(r, 0)
    r = tl.minimum(r, N)

    c = e - (N - r) * (N - r + 1) // 2
    src = r * N + c
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + e, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        numel = N * (N + 1) // 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
