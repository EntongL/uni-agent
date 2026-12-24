import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(emb_ptr, params_ptr, idx_ptr, out_ptr,
                    n_rows, dim, n_params,
                    BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    offs_d = tl.arange(0, BLOCK_DIM)

    mask_r = offs_r < n_rows
    mask_2d = mask_r[:, None]

    idx = tl.load(idx_ptr + offs_r, mask=mask_r, other=0)

    # gather embedding rows: acc[r, d] = emb[idx[r], d]
    acc = tl.load(emb_ptr + idx[:, None] * dim + offs_d[None, :], mask=mask_2d, other=0.0)

    # broadcast-add every additive param (shape [dim]) over all rows
    for k in tl.range(0, n_params):
        p = tl.load(params_ptr + k * dim + offs_d)
        acc += p[None, :]

    out = out_ptr + offs_r[:, None] * dim + offs_d[None, :]
    tl.store(out, acc, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # embedding table (parameter init), shared with the reference
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        # additive params, one per entry in the reference ParameterDict
        self.params = nn.ParameterList([param_dict[name] for name in param_dict])

    def forward(self, x):
        emb = self.embedding.weight
        idx = x
        n_rows = idx.shape[0]
        dim = self.embedding_dim
        n_params = len(self.params)

        params_flat = torch.cat([p.reshape(-1) for p in self.params]) \
            if n_params > 1 else self.params[0]

        out = torch.empty((n_rows, dim), dtype=emb.dtype, device=emb.device)

        BLOCK_DIM = triton.next_power_of_2(dim)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
        _emb_add_kernel[grid](emb, params_flat, idx, out, n_rows, dim, n_params,
                              BLOCK_ROWS=BLOCK_ROWS, BLOCK_DIM=BLOCK_DIM)
        return out
