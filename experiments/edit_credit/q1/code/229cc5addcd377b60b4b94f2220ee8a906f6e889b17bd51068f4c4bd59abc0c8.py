import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_add_kernel(weight_ptr,
                      indices_ptr,
                      params_ptr,
                      out_ptr,
                      N, D,
                      num_params,
                      BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    dmask = cols < D
    idx = tl.load(indices_ptr + r)
    base = idx * D
    e = tl.reshape(tl.load(weight_ptr + base[:, None] + cols[None, :],
                           mask=dmask[None, :], other=0.0), (BLOCK_D,))
    # out[r, d] = weight[idx[r], d] + sum_p param_p[d]
    for p in range(num_params):
        e += tl.load(params_ptr + p * D + cols, mask=dmask, other=0.0)
    tl.store(out_ptr + r * D + cols, e, mask=dmask)


def _next_pow2(n):
    # smallest power of two >= n, without max()/bit_length
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_params = len(param_dict)
        self.params = torch.stack(list(param_dict.values()))

    def forward(self, x):
        N = x.shape[0]
        D = self.embedding_dim
        weight = self.embedding.weight
        params = self.params  # (P, D), contiguous on device
        out = torch.empty((N, D), device=x.device, dtype=weight.dtype)
        BLOCK_D = _next_pow2(D)
        _embed_add_kernel[(N,)](
            weight, x, params, out,
            N, D,
            self.num_params,
            BLOCK_D=BLOCK_D,
        )
        return out
