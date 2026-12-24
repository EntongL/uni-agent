import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, H, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    half_h = H // 2
    row = pid // half_h          # flattened outer row
    j = pid % half_h             # position within the output (last dim = H/2)

    # NPU GLU pairs consecutive elements: out[j] = relu6(x[2j]) * relu6(x[2j+1])
    a_off = row * H + 2 * j
    b_off = row * H + 2 * j + 1

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < half_h

    a = tl.load(x_ptr + a_off + offs, mask=mask)
    b = tl.load(x_ptr + b_off + offs, mask=mask)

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
        rows = 1
        for d in x.shape[:-1]:
            rows *= d
        out = torch.empty((rows, half), dtype=x.dtype, device=x.device)
        out = out.reshape(x.shape[:-1] + (half,))

        total = rows * half
        BLOCK_SIZE = triton.next_power_of_2(half)
        _relu6_glu_kernel[(total,)](x, out, half, BLOCK_SIZE=BLOCK_SIZE)
        return out
