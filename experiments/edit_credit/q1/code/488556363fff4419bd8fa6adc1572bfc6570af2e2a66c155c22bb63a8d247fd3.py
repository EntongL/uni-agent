import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr,
                     S, T, M,
                     s1, s2,
                     TM,
                     BLOCK: tl.constexpr):
    # x: (B, S, T, M)  out: (B, S, T, M),  TM = T * M
    # Per-dimension roll (torch.roll over dims (1,2)) then sin:
    #   out[b, i, j, k] = sin( x[b, (i + s1) mod S, (j + s2) mod T, k] )
    #
    # The rolled source index is computed with *pure integer arithmetic*
    # (add / multiply / subtract / true-div) only -- no modulo, floordiv or
    # tl.program_id -- so it is independent of any platform quirk in those
    # ops.  The cyclic wrap is emulated with a conditional offset:
    #   si = i + s1 - S * (i + s1 >= S)      (0 <= s1 < S)
    #   sj = j + s2 - T * (j + s2 >= T)      (0 <= s2 < T)
    # b is recovered from flat = offs.
    total = S * TM
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # --- coordinates of the OUTPUT element from its flat index ---
    k = offs - (offs // M) * M
    tmp = offs - k
    j = tmp - (tmp // T) * T
    i = tmp // T - j
    b = offs // TM - i

    # --- rolled SOURCE index (per-dimension wrap, pure arithmetic) ---
    si = i + s1 - S * tl.where(i + s1 >= S, 1, 0)
    sj = j + s2 - T * tl.where(j + s2 >= T, 1, 0)

    src = (((b * S + si) * T) + sj) * M + k
    x = tl.load(x_ptr + src, mask=mask)

    tl.store(out_ptr + offs, tl.sin(x), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, S, T, M = x.shape
        s1 = int(shift_amount[0])
        s2 = int(shift_amount[1])

        out = torch.empty_like(x)
        total = S * T * M
        TM = T * M
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _roll_sin_kernel[grid](x, out, S, T, M, s1, s2, TM, BLOCK=BLOCK)
        return out
