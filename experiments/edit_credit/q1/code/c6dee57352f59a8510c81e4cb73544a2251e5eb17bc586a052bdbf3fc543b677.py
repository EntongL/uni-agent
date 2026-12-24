import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_round_kernel(wptr, iptr, optr, D, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    o = tl.arange(0, B)
    tok = tl.load(iptr + r)
    m = o < D
    v = tl.load(wptr + tok * D + (j * B + o), mask=m)
    v = tl.math.round(v)
    tl.store(optr + r * D + (j * B + o), v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

    def forward(self, x):
        dev = self.embedding.weight.device
        w = self.embedding.weight
        idx = x.to(dev)
        N = idx.numel()
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        B = max(16, triton.next_power_of_2(D))
        grid = (N, triton.cdiv(D, B))
        _embed_round_kernel[grid](w, idx, out, D, B=B)
        return out
