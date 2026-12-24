import torch
import triton
import triton.language as tl


# Reference semantics:
#   x = torch.isneginf(x)   # elementwise: (x == -inf)  -> bool tensor
#   x = torch.isnan(x)      # isnan applied to that bool tensor
# A boolean element is never NaN, so torch.isnan of a bool tensor yields all False.
# We mirror this exactly in Triton: compute isneginf as a numeric 0/1 value, then
# apply isnan to that value via (v != v) (NaN is the only self-unequal value; a
# finite 0/1 intermediate is never NaN -> False everywhere).
@triton.jit
def _isneginf_then_isnan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    # torch.isneginf(x): element equals negative infinity
    neginf_bool = (x == float("-inf"))
    # materialize the intermediate bool tensor as its numeric value (0.0 / 1.0)
    inter_val = tl.where(neginf_bool, 1.0, 0.0)
    # torch.isnan(intermediate bool tensor): NaN is the only value != itself;
    # a finite 0/1 intermediate is never NaN, so this yields False everywhere.
    isnan_res = (inter_val != inter_val)
    tl.store(OUT + block_off, isnan_res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        if n_elements == 0:
            return out
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_then_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
