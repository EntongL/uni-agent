import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_add_kernel(embed_ptr, idx_ptr, P, pidx, out_ptr,
                      E, N, K,
                      BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, BLOCK_E)
    base = pid * BLOCK_E
    e_mask = (base + offs_e) < E

    # load token indices for the rows in this program (padded rows -> 0)
    e = base + offs_e
    e_safe = tl.where(e_mask, e, 0)
    idx = tl.load(idx_ptr + e_safe, mask=e_mask, other=0)

    # load embedding block [BLOCK_E, BLOCK_K]
    emb = tl.load(embed_ptr + idx[:, None] * E + offs_k[None, :],
                  mask=e_mask[:, None], other=0.0)

    # add each param vector (shape [K]) -> broadcast over rows
    for i in tl.static_range(N):
        which = tl.load(pidx + i)
        pv = tl.load(P + which * K + offs_k)
        emb += pv[None, :]

    tl.store(out_ptr + e_safe[:, None] * K + offs_k[None, :], emb,
             mask=e_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)
        self._K = embedding_dim
        self._num_params = len(param_dict)

    def forward(self, x):
        K = self._K
        E = self.embedding.weight.shape[1]
        N = self._num_params

        # gather param vectors into a single contiguous buffer, plus an index
        # tensor so the kernel can address P + which*K + offs_k
        params = torch.stack([p for p in self.param_dict.values()], dim=0)
        pidx = torch.zeros(N, dtype=torch.int32, device=x.device)

        out = torch.empty(x.shape[0], K, dtype=self.embedding.weight.dtype, device=x.device)

        BLOCK_K = max(16, triton.next_power_of_2(K))
        BLOCK_E = 16
        grid = (triton.cdiv(x.shape[0], BLOCK_E),)
        _embed_add_kernel[grid](
            self.embedding.weight, x, params, pidx, out,
            E, N, K,
            BLOCK_E=BLOCK_E, BLOCK_K=BLOCK_K,
        )
        return out
