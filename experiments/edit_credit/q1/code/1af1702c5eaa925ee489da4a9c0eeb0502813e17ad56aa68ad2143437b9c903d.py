import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(X_ptr, E_ptr, OUT_ptr, MN, K,
                     BX: tl.constexpr, KB: tl.constexpr):
    pid = tl.program_id(0)
    NEG = float("-inf")
    x_offs = pid * BX + tl.arange(0, BX)
    xm = x_offs < MN
    xv = tl.load(X_ptr + x_offs, mask=xm, other=NEG)
    xv_valid = (xv != NEG)
    rowhit = tl.zeros((BX,), dtype=tl.int32)
    for e0 in range(0, K, KB):
        e_offs = e0 + tl.arange(0, KB)
        em = e_offs < K
        ev = tl.load(E_ptr + e_offs, mask=em, other=NEG)
        ev_valid = (ev != NEG)
        eq = (xv[:, None] == ev[None, :])
        eq = eq & (xv_valid[:, None] & ev_valid[None, :])
        rowhit = rowhit | tl.max(eq.to(tl.int32), 1)
    rowhit = rowhit & xm.to(tl.int32)
    tileany = tl.max(rowhit, 0)
    tl.atomic_max(OUT_ptr, tileany)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.zeros(elements_shape, dtype=torch.float32))

    def forward(self, x, elements):
        x = x.contiguous().float()
        elements = elements.contiguous().float()
        MN = int(x.numel())
        K = int(elements.numel())
        BX = 64
        KB = 128
        KB = min(KB, triton.next_power_of_2(max(K, 1)))
        BXc = triton.next_power_of_2(max(BX, 1))
        OUT = torch.zeros(1, dtype=torch.int32, device=x.device)
        grid = (triton.cdiv(MN, BXc),)
        _isin_any_kernel[grid](x, elements, OUT, MN, K, BX=BXc, KB=KB)
        return OUT.to(torch.int64).reshape(()).bool().any()
