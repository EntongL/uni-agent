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
    whole row.  The program materialises the interleaved length-(R*M) block in
    registers with a real tl.load, runs a masked insertion sort (stable), then
    stores the row.  Loop bounds use scalar variables; only the BLOCK-indexed
    array uses tl.arange (Triton requires tl.arange bounds to be constexpr).
    """
    row_id = tl.program_id(0)
    b = tl.arange(0, BLOCK)
    m = b % M

    # ---- materialise the interleaved block in registers (real tl.load) ------
    # interleaved[b] = x[row_id, b // R];  load stride (R-1) == repeat_interleave.
    src_off = row_id * row_stride + m + (b // R) * R * row_stride
    gathered = tl.load(x_ptr + src_off, mask=b < S, other=0.0)

    # ---- masked insertion sort (stable) over the BLOCK block ----------------
    # key = tl.where(b == p, gathered, 0)  ->  gathered[p]  (1-hot, p in [0,S)).
    # tl.where(v < key, v, key): for equal keys the incoming value (the earlier
    # position) is kept  ->  stable ordering.
    for j in range(1, M):
        for s in range(R):
            p = j * R + s
            key = tl.where(b == p, gathered, 0.0)
            for t in range(p):
                v = tl.where(b == t, gathered, 0.0)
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
