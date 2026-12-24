import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(X, OUT,
                    S,
                    R0, R1, R2, R3,
                    A0, A1, A2, A3,
                    NROWS,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs = tl.arange(0, BLOCK)
    mask = offs < S

    for row in range(pid, NROWS, nprog):
        # decode row -> (i0, i1, i2, i3)
        i3 = row % R3
        t = row // R3
        i2 = t % R2
        t = t // R2
        i1 = t % R1
        t = t // R1
        i0 = t % R0

        base = i0 * A0 + i1 * A1 + i2 * A2 + i3 * A3

        # load the whole row once
        vals = tl.load(X + base + offs * A1, mask=mask, other=float('inf'))

        # argsort: rank[j] = #{ i < j : v[i] < v[j] }
        # (strict < => equal values keep their relative order, matching the
        #  backend's observed tie-break convention)
        for j in range(0, S):
            vj = tl.sum(tl.where(offs == j, vals, 0.0))
            cnt = tl.sum(tl.where((offs < j) & (vals < vj), 1, 0))
            tl.store(OUT + base + j * A1, cnt)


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
        NROWS = R[0] * R[1] * R[2] * R[3]
        BLOCK = triton.next_power_of_2(S)
        grid = (256,)
        _argsort_kernel[grid](x, out, S, R[0], R[1], R[2], R[3],
                              A[0], A[1], A[2], A[3], NROWS, BLOCK=BLOCK)
        return out
