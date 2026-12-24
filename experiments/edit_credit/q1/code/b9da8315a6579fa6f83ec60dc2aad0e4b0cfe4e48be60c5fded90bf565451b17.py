import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sin_clamp_kernel(idx_ptr, w_ptr, out_ptr,
                          D, max_norm,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.load(idx_ptr + pid)
    d = tl.arange(0, BLOCK)
    mask = d < D
    base = i.to(tl.int64) * D
    x = tl.load(w_ptr + base + d, mask=mask)
    s = tl.sin(x)
    s = tl.clamp(s, -max_norm, max_norm)
    tl.store(out_ptr + pid * D + d, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, max_norm):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.max_norm = max_norm
        self.embedding_layer = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_layer.weight.data.uniform_(-1.0, 1.0)

    def forward(self, x):
        weight = self.embedding_layer.weight
        D = weight.shape[1]
        B = x.shape[0]
        out = torch.empty((B, D), dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(D)
        _emb_sin_clamp_kernel[(B,)](x, weight, out, D, self.max_norm,
                                    BLOCK=BLOCK)
        return out
