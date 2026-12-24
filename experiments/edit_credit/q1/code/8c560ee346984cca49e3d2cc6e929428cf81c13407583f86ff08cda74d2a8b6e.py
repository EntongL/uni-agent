import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    X, IDX, OUT,
    M, N,
    dim,
    BLOCK: tl.constexpr,
):
    # grid is over the selected rows (len(index))
    pid = tl.program_id(0)
    idx = tl.load(IDX + pid)  # long

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    if dim == 0:
        # select rows: out[i, j] = x[idx[i], j]
        offs = idx * N + cols
    else:
        # select cols: out[i, j] = x[i, idx[j]]
        offs = pid * N + cols  # placeholder, replaced below

    if dim == 0:
        vals = tl.load(X + offs, mask=mask, other=0.0)
        out_offs = pid * N + cols
        tl.store(OUT + out_offs, -vals, mask=mask)
    else:
        # loop over all M rows for each selected column
        rows = tl.arange(0, BLOCK)
        for r in range(0, M):
            src = r * N + idx
            out_offs = r * N + pid
            vals = tl.load(X + src)
            tl.store(OUT + out_offs, -vals)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        x = x.contiguous()
        index = index.contiguous()
        shape = list(x.shape)
        n_idx = index.shape[0]
        out_shape = shape[:dim] + [n_idx] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if dim == 0:
            M = shape[0]
            N = x.numel() // M if M > 0 else 0
            grid = (n_idx,)
            BLOCK = triton.next_power_of_2(max(1, N))
            _index_select_neg_kernel[grid](
                x, index, out, M, N, 0, BLOCK=BLOCK,
            )
        else:
            # flatten: treat as (M, N) with dim==1
            N = shape[dim]
            M = x.numel() // N if N > 0 else 0
            grid = (n_idx,)
            BLOCK = triton.next_power_of_2(max(1, M))
            _index_select_neg_kernel[grid](
                x, index, out, M, N, 1, BLOCK=BLOCK,
            )
        return out
