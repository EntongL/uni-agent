import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_lor_kernel(
    w_ptr,        # *f32  embedding weight, shape (V, D) row-major
    x_ptr,        # *i64  index tensor x, shape (N,)
    y_ptr,        # *i64  index tensor y, shape (N,)
    out_ptr,      # *i1   output bool tensor, shape (N, D)
    D,            # embedding_dim (i32)
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    dmask = cols < D

    xi = tl.load(x_ptr + row)
    yi = tl.load(y_ptr + row)

    # weight[i, d] = w[i * D + d]
    xv = tl.load(w_ptr + xi.to(tl.int32) * D + cols, mask=dmask, other=0.0)
    yv = tl.load(w_ptr + yi.to(tl.int32) * D + cols, mask=dmask, other=0.0)

    res = (xv != 0.0) | (yv != 0.0)
    tl.store(out_ptr + row * D + cols, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        w = self.embedding.weight
        N = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=torch.bool, device=x.device)
        if N > 0:
            BLOCK_D = max(16, triton.next_power_of_2(D))
            _embed_lor_kernel[(N,)](w, x, y, out, D, BLOCK_D=BLOCK_D)
        return out
