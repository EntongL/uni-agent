import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_round_kernel(W, Idx, Out,
                      N, E,
                      BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(Idx + pid)
    offs_e = tl.arange(0, BLOCK_E)
    offs_e = tl.where(offs_e < E, offs_e, 0)
    base = W + row * E
    mask = offs_e < E
    x = tl.load(base + offs_e, mask=mask)
    # torch.round = half away from zero, via tl.floor + tl.where
    neg = x < 0
    rpos = tl.floor(x + 0.5)
    rneg = tl.floor(x - 0.5)
    r = tl.where(neg, rneg, rpos)
    tl.store(Out + pid * E + offs_e, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        W = self.embedding.weight
        idx = x.reshape(-1).contiguous()
        N = idx.numel()
        E = self.embedding_dim
        out = torch.empty((N, E), device=W.device, dtype=W.dtype)
        BLOCK_E = triton.next_power_of_2(max(1, E))
        if N > 0:
            _emb_round_kernel[(N,)](W, idx, out, N, E, BLOCK_E=BLOCK_E)
        return out


if __name__ == "__main__":
    m = ModelNew(1000, 50)
    inp = torch.tensor([1, 2, 3])
    print(m(inp).shape)
