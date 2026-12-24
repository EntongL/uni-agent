import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # torch.sort(x, dim=0) sorts each column independently (stable, ascending).
    # Then repeat_interleave repeats each sorted row `repeat` times along dim 0.
    # N == BLOCK_N (64). Each program handles one column c.
    c = tl.program_id(0)

    p = tl.arange(0, BLOCK_N)
    vals = tl.load(x_ptr + p * N + c)

    # Stable rank of each element within the column:
    # rank[p] = #{q : vals[q] < vals[p]} + #{q : vals[q] == vals[p] and q < p}
    less = (vals[None, :] < vals[:, None])                       # [p, q]
    tie_before = (vals[None, :] == vals[:, None]) & (p[None, :] > p[:, None])
    rank = tl.sum((less | tie_before).to(tl.int32), axis=1)      # [p]

    # sorted_vals[r] = vals[p] where rank[p] == r
    onehot = (rank[None, :] == p[:, None]).to(vals.dtype)        # [r, p]
    sorted_vals = tl.sum(onehot * vals[None, :], axis=1)         # [r]

    # repeat_interleave along dim 0: out row i = sorted_vals[i // repeat]
    i = tl.arange(0, BLOCK_N)
    for k in tl.range(0, repeat):
        out_row = i * repeat + k
        tl.store(out_ptr + out_row * N + c, sorted_vals[out_row // repeat])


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
            BLOCK_N=N,
        )
        return out
