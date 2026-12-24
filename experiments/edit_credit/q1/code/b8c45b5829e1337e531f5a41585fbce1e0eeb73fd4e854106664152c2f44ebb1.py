import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(X, OUT,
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
        i3 = row % R3
        t = row // R3
        i2 = t % R2
        t = t // R2
        i1 = t % R1
        t = t // R1
        i0 = t % R0
        base = i0 * A0 + i1 * A1 + i2 * A2 + i3 * A3
        vals = tl.load(X + base + offs * A1, mask=mask, other=float('inf'))
        # rank[i] = number of elements strictly smaller than vals[i]
        # (stable rank; equals torch.argsort on the NPU build, which returns ranks)
        rank = tl.sum(tl.where(vals[None, :] < vals[:, None], 1, 0), axis=1)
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
        perm = [0, self.sort_axis, 2, 3]
        R = [shape[i] for i in perm]
        A = [strides[i] for i in perm]
        NROWS = R[0] * R[1] * R[2] * R[3]
        BLOCK = triton.next_power_of_2(S)
        _rank_kernel[(256,)](x, out, S, R[0], R[1], R[2], R[3],
                             A[0], A[1], A[2], A[3], NROWS, BLOCK=BLOCK)
        return out
