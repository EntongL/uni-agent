import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, D0, D1, D2, D3,
                        SUB: tl.constexpr, ISUB: tl.constexpr):
    # one program handles (i0, i3-subwindow); loops over all j; reduces over j.
    # acc shape [D2, SUB] indexed by (i2, i3-within-subwindow).
    pid = tl.program_id(0)
    i0 = pid // ISUB
    si = pid % ISUB
    i3s = si * SUB

    offs = tl.arange(0, SUB)
    i3_offs = i3s + offs
    i3m = offs < (D3 - i3s)
    i2_offs = tl.arange(0, D2)
    j_offs = tl.arange(0, D1)

    # 2-D mask [D2, SUB]
    mask2 = i3m[None, :]  # broadcast over i2

    acc = tl.full((D2, SUB), float("-inf"), tl.float32)
    for j in tl.range(0, D1):
        # x[(i0*D1 + j)*D2 + i2]*D3 + i3_offs : shape [D2, SUB]
        ptrs = x_ptr + ((i0 * D1 + j) * D2 + i2_offs[:, None]) * D3 + i3_offs[None, :]
        val = tl.load(ptrs, mask=mask2, other=float("-inf"))
        acc = tl.maximum(acc, val)
    sig = 1.0 / (1.0 + tl.exp(-acc))
    # out[i0][0][i2][i3_offs] flat = (i0*D2 + i2)*D3 + i3_offs : shape [D2, SUB]
    tl.store(out_ptr + (i0 * D2 + i2_offs[:, None]) * D3 + i3_offs[None, :],
             sig, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        SUB = 64
        ISUB = triton.cdiv(D3, SUB)
        grid = D0 * ISUB
        _max_sigmoid_kernel[(grid,)](x, out, D0, D1, D2, D3, SUB, ISUB)
        return out
