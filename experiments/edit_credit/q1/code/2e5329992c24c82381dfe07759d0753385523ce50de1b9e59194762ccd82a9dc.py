import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    # each program handles a strided set of tiles
    tile_size = BLOCK * num_progs
    for base in range(pid * BLOCK, total, tile_size):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        # tanh via exp
        ex = tl.exp(2.0 * x)
        result = (ex - 1.0) / (ex + 1.0)
        tl.store(Out + offs, result, mask=mask)


@triton.jit
def median_kernel(Val, Out, N, BLOCK: tl.constexpr):
    # Binary search for the median in [-1, 1]
    # N is even, median = (k-th + (k+1)-th) / 2 where k = N//2
    lo = -1.0
    hi = 1.0
    # 30 iterations for float32 precision
    for _ in range(30):
        mid = (lo + hi) * 0.5
        # count elements <= mid
        count = tl.zeros([1], dtype=tl.int32)
        for base in range(0, N, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Val + offs, mask=mask, other=2.0)
            count += tl.sum((v <= mid).to(tl.int32))
        count = tl.sum(count)
        if count >= N // 2:
            hi = mid
        else:
            lo = mid
    # Now lo and hi are very close; the median is approximately (lo+hi)/2
    # But we need the actual median value. Let's do a final pass:
    # Find the k-th smallest value more precisely.
    # Since lo and hi bracket the median tightly, use (lo+hi)/2
    result = (lo + hi) * 0.5
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (128, 3, 32, 32)
        # Compute tanh(x) then median
        flat = x.reshape(-1)
        n = flat.numel()
        out_tanh = torch.empty_like(flat)
        result = torch.empty((), device=x.device, dtype=x.dtype)

        tanh_kernel[(256,)](flat, out_tanh, n, BLOCK=4096)
        median_kernel[(1,)](out_tanh, result, n, BLOCK=4096)

        return result.reshape(())
