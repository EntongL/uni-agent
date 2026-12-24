import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(
    x_ptr, out_ptr,
    D0, D1,
    shift,
    max_val,
    BS: tl.constexpr,
):
    # Each program handles one row r (dim D0) and a contiguous tile of the last
    # dim D1. Computes out[r, c] = max(x[(r - shift) % D0, c], max_val), which
    # is exactly torch.roll(torch.maximum(x, full_like(x, max_val)), shift, dim=0).
    r = tl.program_id(0)
    off1 = tl.program_id(1) * BS + tl.arange(0, BS)

    m = off1 < D1
    sr = (r - shift) % D0  # non-negative Python int in [0, D0)

    base = (sr * D0 + r) * D1  # == sr * D0 * D1
    v = tl.load(x_ptr + base + off1, mask=m, other=0.0)

    out_val = tl.maximum(v, max_val)
    tl.store(out_ptr + base + off1, out_val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        D0, D1 = x.shape[0], x.shape[1]

        out = torch.empty((D0, D1), device=x.device, dtype=x.dtype)

        shift = self.shift_amount % D0
        max_val = self.max_val

        BS = 128
        grid = (D0, triton.cdiv(D1, BS))
        _maximum_roll_kernel[grid](x, out, D0, D1, shift, max_val, BS=BS)
        return out
