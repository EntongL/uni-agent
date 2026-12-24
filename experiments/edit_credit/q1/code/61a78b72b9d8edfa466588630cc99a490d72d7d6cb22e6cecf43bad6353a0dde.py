import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    e32 = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = e32 < numel

    # ---- exact row index r = N - ceil((sqrt(8e+1) - 1) / 2), scalar int32 only ----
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
    r = tl.where(valid, r, 0)
    r = tl.maximum(r, 0)
    r = tl.minimum(r, N)

    # ---- col c = e - r*(N-r) ; source offset (int64 arithmetic only) ----
    c = (e32.to(tl.int64) - r.to(tl.int64) * (N - r).to(tl.int64)).to(tl.int32)
    src = r.to(tl.int64) * N + c.to(tl.int64)
    val = tl.load(x_ptr + src, mask=valid)
    tl.store(out_ptr + tl.where(valid, e32, 0).to(tl.int64), val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        numel = N * (N + 1) // 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, N, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
