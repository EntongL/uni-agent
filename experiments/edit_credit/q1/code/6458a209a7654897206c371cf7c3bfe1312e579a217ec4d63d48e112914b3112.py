import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr):
    # x shape: (batch, 3, 64, 64)
    # other shape: (1, 64, 64)
    # Reference computation:
    #   prod_val = prod(x, dim=1)  # shape (batch, 1, 64, 64)
    #   result = bitwise_xor(prod_val.int64, other.int64).float32  # shape (batch, 64, 64)
    # float32 -> int64 is truncation toward zero
    # int64 -> float32 is exact conversion of the integer value to float
    b = tl.program_id(0)
    idx = tl.arange(0, 4096)
    x0 = tl.load(x_ptr + b * 3 * 4096 + 0 * 4096 + idx)
    x1 = tl.load(x_ptr + b * 3 * 4096 + 1 * 4096 + idx)
    x2 = tl.load(x_ptr + b * 3 * 4096 + 2 * 4096 + idx)
    prod_val = x0 * x1 * x2
    other_val = tl.load(other_ptr + idx)
    # float32 -> int64 (truncation), xor, then int64 -> float32
    # Since values are from randn, they're in range [-~5, ~5] typically
    # prod of 3 such values is small, so int32 is sufficient
    a = prod_val.to(tl.int64)
    b_val = other_val.to(tl.int64)
    xor_result = a ^ b_val
    result = xor_result.to(tl.float32)
    tl.store(out_ptr + b * 4096 + idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(batch,)](x, self.other, out)
        return out
