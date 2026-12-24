import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Elementwise tanh into y (real tl.load / tl.store kernel)."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.math.tanh(x)
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def _minmax_kernel(y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Reduce global min (out[0]) and max (out[1]) of y in one pass."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    ym = tl.where(mask, y, float("inf"))
    yx = tl.where(mask, y, float("-inf"))
    tl.atomic_min(out_ptr + 0, tl.min(ym))
    tl.atomic_max(out_ptr + 1, tl.max(yx))


@triton.jit
def _count_kernel(y_ptr, t_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """c[0] = #elements < t, c[1] = #elements <= t."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    t = tl.load(t_ptr)
    below = tl.sum(tl.where(y < t, 1, 0).to(tl.int32))
    atbelow = tl.sum(tl.where(y <= t, 1, 0).to(tl.int32))
    tl.atomic_add(c_ptr + 0, below)
    tl.atomic_add(c_ptr + 1, atbelow)


@triton.jit
def _select_kernel(y_ptr, t_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Return the min y satisfying y >= t and y <= t (the rank value)."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    t = tl.load(t_ptr)
    qual = tl.where((y >= t) & (y <= t), y, float("inf"))
    tl.atomic_min(out_ptr, tl.min(qual))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        dev = x.device
        dt = x.dtype

        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _tanh_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK)

        mm = torch.empty(2, dtype=dt, device=dev)
        mm[0] = float("inf")
        mm[1] = float("-inf")
        _minmax_kernel[grid](y, mm, n, BLOCK_SIZE=BLOCK)
        mn = mm[0].item()
        mx = mm[1].item()

        def rank_value(rank):
            lo = mn
            hi = mx
            for _ in range(70):
                mid = (lo + hi) * 0.5
                t = torch.tensor([mid], dtype=dt, device=dev)
                c = torch.zeros(2, dtype=torch.int32, device=dev)
                _count_kernel[grid](y, t, c, n, BLOCK_SIZE=BLOCK)
                if c[1].item() > rank:
                    hi = mid
                else:
                    lo = mid
            t = torch.tensor([mid], dtype=dt, device=dev)
            out = torch.full((1,), float("inf"), dtype=dt, device=dev)
            _select_kernel[grid](y, t, out, n, BLOCK_SIZE=BLOCK)
            return out.item()

        if n % 2 == 1:
            return rank_value(n // 2)
        else:
            return (rank_value(n // 2 - 1) + rank_value(n // 2)) * 0.5
