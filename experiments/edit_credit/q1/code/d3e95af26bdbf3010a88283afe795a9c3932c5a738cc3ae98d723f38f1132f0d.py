import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_nan_to_num_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    SQRT2_INV: tl.constexpr = 0.7071067811865476
    gelu = 0.5 * x * (1.0 + tl.erf(x * SQRT2_INV))

    # nan_to_num default semantics for fp32:
    #   nan -> 0.0, +inf -> +finfo.max, -inf -> -finfo.max
    FLOAT_MAX = 3.4028234663852886e+38
    NEG_INF = float("-inf")
    POS_INF = float("inf")
    neg_inf_mask = (gelu == NEG_INF)
    pos_inf_mask = (gelu == POS_INF)
    nan_mask = (gelu != gelu)

    gelu = tl.where(neg_inf_mask, -FLOAT_MAX, gelu)
    gelu = tl.where(pos_inf_mask, FLOAT_MAX, gelu)
    gelu = tl.where(nan_mask, 0.0, gelu)

    out_block_ptr = OUT + block_offset
    tl.store(out_block_ptr, gelu, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_nan_to_num_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
