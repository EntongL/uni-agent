import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(
    x_ptr,
    W_ptr,
    b_ptr,
    out_ptr,
    N,          # number of selected rows (batch)
    E,          # embedding_dim
    D,          # classes (num_cols of W)
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    nn_mask = n < N
    # W is (E, D) row-major. out[n, e] = W[e, D_i].
    # Load a contiguous tile W[e, 0:D] (row-major contiguous across D),
    # then pick column D_i with tl.where, avoiding strided scalar gathers.
    D_i = tl.load(x_ptr + n, mask=nn_mask, other=0)
    d = tl.arange(0, BLOCK_D)
    d_mask = d < D
    for e0 in range(0, E, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        e_mask = e < E
        # tile: [BLOCK_E, BLOCK_D], contiguous in memory (row-major W)
        tile = tl.load(W_ptr + e[:, None] * D + d[None, :],
                       mask=e_mask[:, None] & d_mask[None, :], other=0.0)
        # pick column D_i for each e-row
        vals = tl.sum(tl.where(d[None, :] == D_i, tile, 0.0), axis=1)
        bias = tl.load(b_ptr + e, mask=e_mask, other=0.0)
        out = tl.maximum(vals + bias, 0.0)
        tl.store(out_ptr + n * E + e, out, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        W = self.seq[0].weight          # (E, C)
        b = self.seq[0].bias            # (E,)
        E = W.shape[0]
        C = W.shape[1]
        x = x.to(torch.int64).reshape(-1)
        N = x.numel()
        out = torch.empty((N, E), device=x.device, dtype=torch.float32)
        grid = (N,)
        _one_hot_embed_kernel[grid](
            x, W, b, out, N, E, C,
            BLOCK_E=32, BLOCK_D=triton.next_power_of_2(C),
        )
        return out.view(-1, E)
