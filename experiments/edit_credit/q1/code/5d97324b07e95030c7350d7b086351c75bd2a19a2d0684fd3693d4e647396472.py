import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(emb_ptr, add_ptr, idx_ptr, out_ptr,
                          S, E, N, R, total,
                          RPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * RPS
    end = base + RPS
    if end > total:
        end = total

    # broadcast add_value once
    offs_e = tl.arange(0, BLOCK_SIZE)
    amask = offs_e < E
    addv = tl.load(add_ptr + offs_e, mask=amask)

    for r in tl.range(base, end):
        d0 = r % S
        b = r // S
        idx = tl.load(idx_ptr + r)
        off = (idx * E) + d0 + offs_e
        m = offs_e < E
        e = tl.load(emb_ptr + off, mask=m)
        tl.store(out_ptr + off, e + addv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = add_value_shape
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        E = self.embedding_dim
        N = self.num_embeddings
        R = B * S

        out = torch.empty((B, S, E), device=indices.device, dtype=self.embedding.weight.dtype)
        emb = self.embedding.weight
        addv = self.add_value

        BLOCK_SIZE = triton.next_power_of_2(E)
        RPS = 64
        num_progs = triton.cdiv(R, RPS)
        grid = (num_progs,)
        _embedding_add_kernel[grid](emb, addv, indices, out,
                                    S, E, N, R, R,
                                    RPS=RPS, BLOCK_SIZE=BLOCK_SIZE)
        return out
