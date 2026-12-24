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
    BLOCK_SIZE: tl.constexpr,
    N_BINS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = x + add_scalar

    # histc semantics over [0,1]: bin index = floor(x * N_BINS), clamped to [0, N_BINS-1]
    # count only elements with 0 <= x <= 1
    in_range = (x >= 0.0) & (x <= 1.0)
    bin_idx = tl.floor(x * N_BINS).to(tl.int32)
    bin_idx = tl.minimum(bin_idx, N_BINS - 1)
    bin_idx = tl.maximum(bin_idx, 0)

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
            x, out, float(self.add_scalar), n_elements,
            BLOCK_SIZE=BLOCK_SIZE, N_BINS=n_bins,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
