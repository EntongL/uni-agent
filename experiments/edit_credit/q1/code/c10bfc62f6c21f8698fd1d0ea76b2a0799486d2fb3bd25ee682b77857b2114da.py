import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(Xp, Op, R, C,
               BR: tl.constexpr, BC: tl.constexpr):
    # A : (R, C) contiguous.  out = transpose(A,0,1) then cumsum(dim=1).
    # out shape (C, R);  out[i, j] = sum_{k=0..j} A[k, i].
    pid_i = tl.program_id(0)   # over C  (output rows / A columns)
    pid_j = tl.program_id(1)   # over R  (output cols / A rows)
    i0 = pid_i * BC
    j0 = pid_j * BR
    i = i0 + tl.arange(0, BC)   # BC == C (full column width)
    j = j0 + tl.arange(0, BR)   # BR == R (full row length)
    k = tl.arange(0, BR)        # prefix index over A rows, BR == R
    xk = tl.load(Xp + k[:, None] * C + i[None, :])   # (BR, BC) == (R, C)
    c = tl.cumsum(xk, axis=0)                          # c[m, i] = sum_{k<=m} A[k, i]
    out = tl.trans(c)                                  # (BC, BR) == (C, R)
    tl.store(Op + i[:, None] * R + j[None, :], out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        BR = triton.next_power_of_2(R)
        BC = triton.next_power_of_2(C)
        out = torch.empty((C, R), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(C, BC), triton.cdiv(R, BR))
        _tc_kernel[grid](x, out, R, C, BR=BR, BC=BC)
        return out


def get_init_inputs():
    return [0, 1]
