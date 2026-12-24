import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # torch.sort(x, dim=0) sorts each column independently (stable, ascending).
    # Then repeat_interleave repeats each sorted row `repeat` times along dim 0.
    # N == BLOCK_N (64). Each program handles one column c.
    c = tl.program_id(0)

    p = tl.arange(0, BLOCK_N)
    vals = tl.load(x_ptr + p * N + c)

    # Stable rank of each element within the column:
    # rank[p] = #{q : vals[q] < vals[p]} + #{q : vals[q] == vals[p] and q < p}
    less = (vals[None, :] < vals[:, None])
    tie_before = (vals[None, :] == vals[:, None]) & (p[None, :] > p[:, None])
    rank = tl.sum((less | tie_before).to(tl.int32), axis=1)

    # sorted_vals[r] = vals[p] where rank[p] == r
    onehot = (rank[None, :] == p[:, None]).to(vals.dtype)
    sorted_vals = tl.sum(onehot * vals[None, :], axis=1)  # [BLOCK_N]

    # Build the full output column (N*repeat rows) in-register and store once.
    # out_row i = sorted_vals[i // repeat].
    for t in tl.range(0, N * repeat, BLOCK_OUT):
        out_row = t + tl.arange(0, BLOCK_OUT)
        ridx = out_row // repeat  # [BLOCK_OUT]
        # gather sorted_vals[ridx] via one-hot along the BLOCK_N axis
        oh = (ridx[:, None] == p[None, :]).to(vals.dtype)  # [BLOCK_OUT, BLOCK_N]
        out_col = tl.sum(oh * sorted_vals[None, :], axis=1)  # [BLOCK_OUT]
        tl.store(out_ptr + out_row * N + c, out_col)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, x.shape[1]), dtype=x.dtype, device=x.device)

        grid = (x.shape[1],)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=N, BLOCK_OUT=256,
        )
        return out
