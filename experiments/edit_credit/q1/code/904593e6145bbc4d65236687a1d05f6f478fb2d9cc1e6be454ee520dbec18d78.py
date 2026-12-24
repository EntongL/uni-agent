import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, D1, D2, D3, R, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i0 = pid // (D2 * D3)
    rem = pid % (D2 * D3)
    i2 = rem // D3
    i3 = rem % D3

    base = x_ptr + (i0 * D1 + i2 * D3 + i3)
    acc = tl.full((), float("-inf"), tl.float32)
    for j in tl.range(0, R):
        offs = tl.arange(0, BLOCK)
        mask = offs < D1
        ptrs = base + j * (D2 * D3) + offs
        val = tl.load(ptrs, mask=mask, other=float("-inf"))
        acc = tl.maximum(acc, tl.max(val, 0))
    sig = 1.0 / (1.0 + tl.exp(-acc))
    out_off = (i0 * D2 + i2) * D3 + i3
    tl.store(out_ptr + out_off, sig.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(D1)
        _max_sigmoid_kernel[(D0 * D2 * D3,)](x, out, D1, D2, D3, D1, BLOCK)
        return out
