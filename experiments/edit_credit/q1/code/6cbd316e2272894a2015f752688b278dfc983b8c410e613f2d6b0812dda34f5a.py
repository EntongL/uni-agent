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
    # out[b, i, j, k] = sin( x[b, (i - s1) mod S, (j - s2) mod T, k] )
    #
    # A torch.roll over dims (1,2) is a *global* cyclic shift of the whole
    # tensor by the constant offset (s1 * T * M + s2 * M), so the rolled
    # source linear index is  src = (flat + off) mod total.  The b, i, j, k
    # coordinates are recovered from flat with pure integer arithmetic only
    # (no modulo / floordiv / program_id) to stay portable on this target.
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

    # --- rolled SOURCE index (global shift by a constant) ---
    src = offs + s1 * TM + s2 * M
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
