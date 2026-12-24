import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, H, stride_h, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # total number of half-rows: all outer dims times H/2
    # We map each program to a unique (outer_row, half) index
    half_h = H // 2
    row = pid // half_h          # which outer row (flattened over leading dims)
    j = pid % half_h             # position within the half dim

    # offsets for the two halves
    base_a = row * H + j
    base_b = row * H + half_h + j

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < half_h

    a_off = base_a + offs
    b_off = base_b + offs

    a = tl.load(x_ptr + a_off, mask=mask)
    b = tl.load(x_ptr + b_off, mask=mask)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    out = a * b
    out_off = row * half_h + j + offs
    tl.store(out_ptr + out_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        last = x.shape[-1]
        half = last // 2
        # number of rows over all leading dims
        rows = 1
        for d in x.shape[:-1]:
            rows *= d
        out = torch.empty((rows, half), dtype=x.dtype, device=x.device)
        out = out.reshape(x.shape[:-1] + (half,))

        total = rows * half
        BLOCK_SIZE = triton.next_power_of_2(half)
        _relu6_glu_kernel[(total,)](x, out, half, half, BLOCK_SIZE=BLOCK_SIZE)
        return out
