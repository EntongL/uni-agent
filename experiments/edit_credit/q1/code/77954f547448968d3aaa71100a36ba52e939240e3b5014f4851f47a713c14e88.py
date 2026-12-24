import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_rank_kernel(X_ptr, OUT_ptr, B, N, M, NPM, D):
    """Per row of D consecutive fp32 values, store the ascending rank (0..D-1)
    of each element into the flattened output.

    X   : contiguous, viewed so a row of D values is contiguous (last axis).
    OUT : contiguous, same layout.  One program handles one output element.
    """
    e = tl.program_id(0)  # flattened output element index in [0, B*N*M)

    # decompose e -> (b, m, n)  with  e = ((b*M + m)*N + n)
    b = e // NPM
    t = e - b * NPM
    m = t // N
    n = t - m * N

    # the D consecutive values of this row (source index n is the last one)
    offs = tl.arange(0, D)
    vals = tl.load(X_ptr + e + offs - (D - 1))

    # ascending argsort of the D values; sorted_keys[d] = source index of d-th value
    sorted_keys, _ = tl.sort(vals, dim=0, descending=False, return_indices=True)

    # rank of source index n == d such that sorted_keys[d] == n
    d_off = n - (D // 2)
    rank = tl.gather(sorted_keys, d_off, axis=0)

    tl.store(OUT_ptr + e, rank.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        nd = len(shape)
        dim = self.dim
        if dim < 0:
            dim += nd
        B = shape[0]
        N = shape[dim]
        M = 1
        for i in range(dim + 1, nd):
            M *= shape[i]
        D = N            # number of values per row
        NPM = N * M      # elements per batch block

        total = B * N * M
        out = torch.empty(total, device=x.device, dtype=x.dtype)

        _row_rank_kernel[(total,)](
            x, out, B, N, M, NPM, D,
        )
        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
