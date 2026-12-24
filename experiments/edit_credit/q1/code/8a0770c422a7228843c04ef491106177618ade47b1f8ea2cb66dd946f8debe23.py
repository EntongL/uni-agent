import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, shift_m, shift_n, BLOCK_SIZE: tl.constexpr):
    # torch.roll(x, shifts=(shift_m, shift_n), dims=(0, 1)):  out[o] = x[(o - shift) % size]
    # (negative shifts handled by the modular wrap-around)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    m = offs // N
    n = offs % N
    src_m = (m - shift_m) % M
    src_n = (n - shift_n) % N

    x = tl.load(X + src_m * N + src_n)
    tl.store(Y + offs, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        # Canonicalize the shift to a plain tuple of Python ints up front.
        # (A Python list such as [1, -2] is normalized to a tuple so the
        #  runtime never has to coerce an ambiguous container.)
        if isinstance(shift, (list, tuple)):
            self.shift = (int(shift[0]), int(shift[1]))
        else:
            self.shift = (int(shift), 0)

    def forward(self, x):
        # self.shift is a plain tuple of ints; index it directly (no runtime coercion).
        shift = self.shift
        sm = shift[0]
        sn = shift[1]

        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, M, N, sm, sn, BLOCK_SIZE=BLOCK_SIZE)
        return out
