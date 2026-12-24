import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel_v3(embed_ptr, idx_ptr, P, out_ptr,
                       E, N, K,
                       BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, BLOCK_E)
    offs_n = tl.arange(0, BLOCK_N)
    base = pid * BLOCK_E

    # true row index for every lane in the block (masked lanes hold garbage,
    # never aliased to a valid row); e_mask gates both load and store.
    e = base + offs_e
    e_mask = e < E

    # token ids: masked lanes are guarded by e_mask, so their value is irrelevant
    idx = tl.load(idx_ptr + e, mask=e_mask, other=0)

    # embedding block [BLOCK_E, BLOCK_K]
    emb = tl.load(embed_ptr + idx[:, None] * E + offs_k[None, :],
                  mask=e_mask[:, None], other=0.0)

    # padded param matrix [BLOCK_N, BLOCK_K] -> reduce over the param axis
    n_mask = offs_n < N
    pv = tl.load(P + offs_n[:, None] * K + offs_k[None, :],
                 mask=n_mask[:, None], other=0.0)
    add = tl.sum(pv, 0)  # [BLOCK_K]
    emb += add[None, :]

    # store to the TRUE row address; masked lanes write nothing (no aliasing)
    tl.store(out_ptr + e[:, None] * K + offs_k[None, :], emb,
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

        params = torch.stack([p for p in self.param_dict.values()], dim=0)
        out = torch.empty(x.shape[0], K, dtype=self.embedding.weight.dtype, device=x.device)

        BLOCK_K = max(16, triton.next_power_of_2(K))
        BLOCK_N = max(1, triton.next_power_of_2(N))
        BLOCK_E = 16
        grid = (triton.cdiv(x.shape[0], BLOCK_E),)
        _emb_add_kernel_v3[grid](
            self.embedding.weight, x, params, out,
            E, N, K,
            BLOCK_E=BLOCK_E, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        )
        return out
