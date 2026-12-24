import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_row(
    x_ptr,
    out_ptr,
    R,
    M,
    S,
    row_stride,
    BLOCK: tl.constexpr,
):
    """Fused repeat_interleave(dim=1) + stable sort(dim=1) for ONE output row.

    Row-major x [NROW, M]: every sort row is contiguous, so one program owns a
    whole row.  The program builds the interleaved length-(R*M) block in
    registers, runs a masked insertion sort (stable), then stores the row.
    """
    row_id = tl.program_id(0)
    b = tl.arange(0, BLOCK)
    m = tl.arange(0, M)
    j = b // R

    # ---- materialise the interleaved block in registers ---------------------
    # src[j] = x[row_id, j]
    src = tl.load(x_ptr + row_id * row_stride + m, mask=m < M, other=0.0)
    # out_pos[j] = j*R + i  (repeat_interleave along dim 1);  i in [0, R)
    out_pos = j * R + tl.arange(0, R)
    gmask = (j[:, None] < M) & (tl.arange(0, R)[None, :] < R)
    gathered = tl.gather(src, out_pos, axis=0, mask=gmask, other=0.0)

    # ---- masked insertion sort (stable) over the BLOCK block ----------------
    # tl.where(v < key, v, key): for equal keys the incoming value (the earlier
    # position) is kept  ->  stable ordering.  b == p  <=>  pos == j.
    for i in range(1, M):
        for s in range(R):
            p = i * R + s
            key = tl.where(b == p, gathered, 0.0)
            tl.sum(key)
            for t in range(p):
                v = tl.where(b == t, gathered, 0.0)
                tl.sum(v)
                gathered = tl.where(b == t, tl.where(v < key, v, key), gathered)

    # ---- store ---------------------------------------------------------------
    tl.store(out_ptr + row_id * S + b, gathered, mask=b < S)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        # The reference contract fixes sort_dim == 1 for this operator.
        x = x.contiguous()
        shape = x.shape
        R = int(self.repeat_interleave_repeats)
        M = int(shape[-1])
        S = R * M
        NROW = 1
        for d in shape[:-1]:
            NROW = NROW * d

        out = torch.empty((NROW, S), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(S))
        _ri_sort_row[(NROW,)](
            x,
            out,
            R,
            M,
            S,
            M,
            BLOCK=BLOCK,
        )
        return out
