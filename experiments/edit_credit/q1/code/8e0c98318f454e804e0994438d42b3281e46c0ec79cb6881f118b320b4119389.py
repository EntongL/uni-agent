import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, MINV, MASKV, N,
    BLOCK_SIZE: tl.constexpr,
):
    # X and OUT are flat 1-D contiguous views. Each program owns a disjoint
    # flat chunk of BLOCK_SIZE elements. OUT has exactly M slots where M is the
    # total number of matches across the whole tensor.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < N
    x = tl.load(X + offs, mask=in_bounds, other=float("-inf"))
    # clamp_min(x, min=MINV)
    x = tl.maximum(x, MINV)
    is_match = x == MASKV
    # Exclusive prefix count of matches within this chunk.
    num_before = tl.cumsum(is_match, 0) - is_match
    out_offs = pid * BLOCK_SIZE + num_before
    tl.store(OUT + out_offs, x, mask=is_match)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        device = x_flat.device
        dtype = x_flat.dtype

        min_f = float(self.min_value)
        mask_f = float(self.mask_value)

        # Number of elements that survive masked_select, needed to size the
        # variable-length output. This is a scalar reduction, not the operator.
        m_count = int(torch.sum(
            torch.clamp_min(x_flat, min=min_f) == mask_f
        ).item())

        if m_count == 0:
            return torch.empty((0,), dtype=dtype, device=device)

        out = torch.empty((m_count,), dtype=dtype, device=device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out, min_f, mask_f, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
