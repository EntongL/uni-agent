import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(X, OUT,
                    S,
                    R0, R1, R2, R3,
                    A0, A1, A2, A3,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # decode pid -> (i0, i1, i2, i3)
    i3 = pid % R3
    pid = pid // R3
    i2 = pid % R2
    pid = pid // R2
    i1 = pid % R1
    pid = pid // R1
    i0 = pid % R0

    # base offset of this row (sort dim is dim 1, contiguous over dims 2,3)
    base = i0 * A0 + i1 * A1 + i2 * A2 + i3 * A3

    offs = tl.arange(0, BLOCK)
    mask = offs < S
    vals = tl.load(X + base + offs * A1, mask=mask, other=float('inf'))

    # stable argsort: rank = number of elements strictly before that are smaller,
    # plus number of equal elements before (tie-break by index)
    # rank[j] = sum_i ( (v[i] < v[j]) | (v[i] == v[j] & i < j) )
    # Build comparison matrix [i, j]
    vi = tl.load(X + base + offs[:, None] * A1, mask=mask[:, None], other=float('inf'))
    vj = tl.load(X + base + offs[None, :] * A1, mask=mask[None, :], other=float('inf'))
    ii = offs[:, None]
    jj = offs[None, :]
    less = vi < vj
    eq = (vi == vj) & (ii < jj)
    rank = tl.sum((less | eq).to(tl.int32), axis=0)
    tl.store(OUT + base + offs * A1, rank, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        S = x.shape[self.sort_axis]
        out = torch.empty_like(x)
        shape = list(x.shape)
        strides = list(x.stride())
        # move sort axis to position 1 (i1)
        perm = [0, self.sort_axis, 2, 3]
        R = [shape[i] for i in perm]
        A = [strides[i] for i in perm]
        BLOCK = triton.next_power_of_2(S)
        grid = (R[0] * R[1] * R[2] * R[3],)
        _argsort_kernel[grid](x, out, S, R[0], R[1], R[2], R[3],
                              A[0], A[1], A[2], A[3], BLOCK=BLOCK)
        return out
