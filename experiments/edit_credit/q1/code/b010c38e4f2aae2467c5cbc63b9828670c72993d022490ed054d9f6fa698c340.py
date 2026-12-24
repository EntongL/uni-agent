import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(W, IV, AV, OUT,
                    B, L, E,
                    BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = pid_m // L
    l = pid_m % L
    idx = tl.load(IV + pid_m)
    d = pid_n * BLOCK_E + tl.arange(0, BLOCK_E)
    val = tl.load(W + idx * E + d)
    av = tl.load(AV + d)
    tl.store(OUT + pid_m * E + d, val + av)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        w = self.embedding.weight
        iv = indices
        av = self.add_value
        B = iv.shape[0]
        L = iv.shape[1]
        E = w.shape[1]
        out = torch.empty((B, L, E), device=w.device, dtype=w.dtype)
        BLOCK_E = 256
        grid = (B * L, triton.cdiv(E, BLOCK_E))
        _emb_add_kernel[grid](w, iv, av, out, B, L, E, BLOCK_E=BLOCK_E)
        return out
