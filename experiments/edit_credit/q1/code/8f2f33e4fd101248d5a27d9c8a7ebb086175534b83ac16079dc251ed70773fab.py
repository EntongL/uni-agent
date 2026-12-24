import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_logical_or_kernel(
    emb_ptr,       # embedding weight table: [vocab_size, embedding_dim]
    x_idx_ptr,     # x indices: [N]
    y_idx_ptr,     # y indices: [N]
    out_ptr,       # output: [N, embedding_dim] bool
    N,             # number of rows
    E,             # embedding_dim
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    xi = tl.load(x_idx_ptr + row)
    yi = tl.load(y_idx_ptr + row)

    # load embedding rows
    x_row = tl.load(emb_ptr + xi * E + offs_e, mask=mask_e, other=0.0)
    y_row = tl.load(emb_ptr + yi * E + offs_e, mask=mask_e, other=0.0)

    # logical_or: nonzero(x) OR nonzero(y)
    result = (x_row != 0) | (y_row != 0)

    tl.store(out_ptr + row * E + offs_e, result, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        N = x.shape[0]
        E = self.embedding_dim

        out = torch.empty((N, E), dtype=torch.bool, device=x.device)

        BLOCK_E = triton.next_power_of_2(E)

        _embedding_logical_or_kernel[(N,)](
            self.embedding.weight,
            x,
            y,
            out,
            N,
            E,
            BLOCK_E=BLOCK_E,
        )

        return out
