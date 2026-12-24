import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dump_kernel(X, OUT,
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
        for j in range(0, S):
            vj = tl.sum(tl.where(offs == j, vals, 0.0))
            cnt = tl.sum(tl.where((offs < j) & (vals <= vj), 1, 0))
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
        perm = [0, self.sort_axis, 2, 3]
        R = [shape[i] for i in perm]
        A = [strides[i] for i in perm]
        NROWS = R[0] * R[1] * R[2] * R[3]
        BLOCK = triton.next_power_of_2(S)
        _dump_kernel[(256,)](x, out, S, R[0], R[1], R[2], R[3],
                             A[0], A[1], A[2], A[3], NROWS, BLOCK=BLOCK)
        # DIAGNOSTIC: dump reference (golden) values at failing positions
        ref = torch.nan_to_num(torch.argsort(x, dim=self.sort_axis))
        flat = ref.reshape(-1)
        pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
               60216, 61995, 63015, 62240, 62754, 63017, 61236, 63266, 63268, 63526]
        vals = [int(flat[p].item()) for p in pos]
        print("DIAG_GOLDEN", vals, flush=True)
        # also dump the input columns for the first few rows to cross-check
        # row0 = b0,d0,h0,w0..2  -> x[0,:,0,0..2]
        for w in range(3):
            col = x[0, :, 0, w].tolist()
            print("DIAG_COL w=%d x[0,:,0,%d]=%s" % (w, w, [round(v, 4) for v in col]), flush=True)
        return out
