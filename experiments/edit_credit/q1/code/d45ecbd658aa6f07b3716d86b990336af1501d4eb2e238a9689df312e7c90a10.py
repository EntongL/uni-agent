import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, numel, BLOCK_SIZE: tl.constexpr):
    # Elementwise gather. Each output element e (0..numel-1) holds the last
    # kept value of row r where r = N - ((est-1)//2) and est = isqrt(8e+1).
    # The element's column is c = e - r*(N-r); source = x[r, c].
    # Addresses are formed as (int64 scalar base) + (int32 arange offset) so
    # no int32->int64 vector cast is materialised (BiSheng HIR rejects it).
    base = tl.program_id(0) * BLOCK_SIZE
    off = tl.arange(0, BLOCK_SIZE)
    e32 = off.to(tl.int32)
    valid = (base + off) < numel

    s2 = 8 * e32 + 1
    top = tl.where(s2 >= 1 << 31, 31, 0)
    top = tl.where(s2 >= 1 << 24, 24, top)
    top = tl.where(s2 >= 1 << 20, 20, top)
    top = tl.where(s2 >= 1 << 16, 16, top)
    top = tl.where(s2 >= 1 << 12, 12, top)
    top = tl.where(s2 >= 1 << 8, 8, top)
    top = tl.where(s2 >= 1 << 4, 4, top)
    top = tl.where(s2 >= 1 << 2, 2, top)
    top = tl.where(s2 >= 1 << 1, 1, top)
    est = 1 << ((top + 1) // 2)
    est = tl.where(est > 0, est, 1)
    for _ in range(0, 6):
        est = (est + s2 // est) // 2
    est = tl.maximum(est, 1)
    est = tl.where(est * est > s2, est - 1, est)
    est = tl.where(est * est > s2, est - 1, est)
    est = tl.where(est * est > s2, est - 1, est)
    est = tl.where(est * est > s2, est - 1, est)
    est = tl.where((est + 1) * (est + 1) <= s2, est + 1, est)
    est = tl.where((est + 1) * (est + 1) <= s2, est + 1, est)
    est = tl.where((est + 1) * (est + 1) <= s2, est + 1, est)
    est = tl.where((est + 1) * (est + 1) <= s2, est + 1, est)
    r = N - ((est - 1) // 2)
    r = tl.maximum(r, 0)
    r = tl.minimum(r, N)

    c = e32 - r * (N - r)
    src = base + r * N + c
    val = tl.load(x_ptr + src, mask=valid)
    tl.store(out_ptr + base + off, val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        total = (M + N) * (M + N + 1) // 2 - (M - 1) * M // 2
        out = torch.empty(total, dtype=x.dtype, device=x.device)
        if total == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, M, N, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
