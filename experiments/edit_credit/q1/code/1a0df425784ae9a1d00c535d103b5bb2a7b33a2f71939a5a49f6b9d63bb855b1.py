import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
                        SUB: tl.constexpr, ISUB: tl.constexpr):
    # one program handles a fixed i0 and a 64-wide i3-subwindow [i3s, i3s+SUB).
    # For each (i2, i3) in the window we need sigmoid(max over j of x[i0,j,i2,i3]).
    # acc shape [D2, SUB]; acc[a, b] == max over j of x[i0, j, i2=a, i3=i3s+b].
    pid = tl.program_id(0)
    i0 = pid // ISUB
    si = pid % ISUB
    i3s = si * SUB

    offs = tl.arange(0, SUB)          # b
    i3_offs = i3s + offs              # absolute i3
    i3m = offs < (D3 - i3s)           # valid b
    i2_offs = tl.arange(0, D2)        # a
    j_offs = tl.arange(0, D1)         # j

    mask2 = i3m[None, :]              # [D2, SUB], valid (a,b)

    acc = tl.full((D2, SUB), float("-inf"), tl.float32)
    for j in tl.range(0, D1):
        # x[(i0*D1 + j)*D2 + a]*D3 + i3_offs  ->  shape [D2, SUB], index [a, b]
        ptrs = x_ptr + ((i0 * D1 + j) * D2 + i2_offs[:, None]) * D3 + i3_offs[None, :]
        val = tl.load(ptrs, mask=mask2, other=float("-inf"))
        acc = tl.maximum(acc, val)
    sig = 1.0 / (1.0 + tl.exp(-acc))
    # out[i0][0][a][i3_offs] flat = (i0*D2 + a)*D3 + i3_offs  ->  shape [D2, SUB]
    tl.store(out_ptr + (i0 * D2 + i2_offs[:, None]) * D3 + i3_offs[None, :],
             sig.to(out_ptr.dtype.element_ty), mask=mask2)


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
        _max_sigmoid_kernel[(grid,)](x, out, D1, D2, D3, SUB, ISUB)
        return out
