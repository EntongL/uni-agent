import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(
    x_ptr,
    out_ptr,
    add_scalar,
    n_elements,
    N_BINS,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = x + add_scalar

    # histc semantics: bins in [0,1], bin width 1/N_BINS
    # bin index = floor(x * N_BINS), clamped; count only if 0 <= x <= 1
    in_range = (x >= 0.0) & (x <= 1.0)
    bin_idx = tl.floor(x * N_BINS).to(tl.int32)
    bin_idx = tl.minimum(bin_idx, N_BINS - 1)
    bin_idx = tl.maximum(bin_idx, 0)
    sel = tl.where(in_range, 1.0, 0.0)

    # accumulate per-bin contributions within this block via atomic to a local
    # counter array is not directly available; use tl.atomic_add into out
    # We do a scatter-add: for each bin b in 0..N_BINS-1 sum where bin_idx==b
    # Use a small reduction loop over bins.
    # Vector of bin_idx; compute per-bin sums by comparing.
    # We'll accumulate atomically per element to avoid N_BINS loops over block.
    # Simplest correct: loop over bins and sum masked selects then atomic_add once.
    for b in tl.static_range(N_BINS):
        cnt = tl.sum(tl.where((bin_idx == b) & in_range, 1.0, 0.0))
        tl.atomic_add(out_ptr + b, cnt)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        n_bins = 10
        out = torch.zeros(n_bins, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _histc_kernel[grid](
            x, out, float(self.add_scalar), n_elements, n_bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
