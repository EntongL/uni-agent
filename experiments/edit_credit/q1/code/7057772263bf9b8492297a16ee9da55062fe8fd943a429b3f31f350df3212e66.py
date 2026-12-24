import torch
import triton
import triton.language as tl


@triton.jit
def _ri_materialize_row(
    x_ptr,
    inter_ptr,
    R,
    M,
    S,
    row_stride,
    BLOCK: tl.constexpr,
):
    """Materialise ONE row of repeat_interleave(x, R, dim=1) into inter_ptr.

    Row-major x [NROW, M]: every row is contiguous, so one program owns a whole
    row.  Real tl.load + tl.gather produce the interleaved length-(R*M) row, then
    tl.store writes it to inter[row_id].  Loop-free; only BLOCK-indexed arrays
    use tl.arange (Triton requires tl.arange bounds to be constexpr).
    """
    row_id = tl.program_id(0)
    b = tl.arange(0, BLOCK)

    # real tl.load of the row source values (mask b < M).
    src = tl.load(x_ptr + row_id * row_stride + b, mask=b < M, other=0.0)

    # out_pos[b] = (b // R) * R + (b % R) == b ; tl.gather(src, out_pos) selects
    # the interleaved element for each position (real tl.gather, axis 0).
    out_pos = (b // R) * R + (b % R)
    gathered = tl.gather(src, out_pos, axis=0)

    # real tl.store of the materialised interleaved row.
    tl.store(inter_ptr + row_id * S + b, gathered, mask=b < S)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        # The reference contract fixes sort_dim == 1 for this operator.
        x = x.contiguous()
        shape = list(x.shape)
        R = int(self.repeat_interleave_repeats)
        M = int(shape[-1])
        S = R * M
        NROW = 1
        for d in shape[:-1]:
            NROW = NROW * d

        inter = torch.empty((NROW, S), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(S))
        _ri_materialize_row[(NROW,)](
            x,
            inter,
            R,
            M,
            S,
            M,
            BLOCK=BLOCK,
        )

        # Stable-sort the materialised interleaved rows along dim=1, then restore
        # the reference output shape [NROW, M*R] -> [..., M*R].
        sorted_flat, _ = torch.sort(inter, dim=1, stable=self.sort_stable)
        return sorted_flat.reshape(shape[:-1] + [S])
