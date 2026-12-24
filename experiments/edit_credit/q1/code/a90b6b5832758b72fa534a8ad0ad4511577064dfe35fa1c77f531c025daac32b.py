import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_lor_kernel(W, Xidx, Yidx, Out,
                    D,
                    BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask_d = d < D
    xi = tl.load(Xidx + row)
    yi = tl.load(Yidx + row)
    a = tl.load(W + xi * D + d, mask=mask_d)
    b = tl.load(W + yi * D + d, mask=mask_d)
    res = (a != 0) | (b != 0)
    tl.store(Out + row * D + d, res, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        W = self.embedding.weight
        D = self.embedding_dim
        x_shape = x.shape
        x_f = x.reshape(-1)
        y_f = y.reshape(-1)
        N = x_f.numel()
        out_f = torch.empty((N, D), dtype=torch.bool, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _emb_lor_kernel[(N,)](W, x_f, y_f, out_f, D, BLOCK_D=BLOCK_D)
        return out_f.reshape(x_shape + (D,))
