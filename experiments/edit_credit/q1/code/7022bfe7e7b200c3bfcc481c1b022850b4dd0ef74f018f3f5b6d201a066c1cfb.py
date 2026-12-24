import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(table_ptr, p1_ptr, p2_ptr, idx_ptr, out_ptr,
                          n_rows, dim,
                          BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    offs_d = tl.arange(0, BLOCK_DIM)

    mask_r = offs_r < n_rows
    mask_2d = mask_r[:, None]

    # gather row indices from the input token ids
    idx = tl.load(idx_ptr + offs_r, mask=mask_r, other=0)

    # full operator in one Triton kernel:
    #   out[r, d] = table[idx[r], d] + param1[d] + param2[d]
    t = tl.load(table_ptr + idx[:, None] * dim + offs_d[None, :], mask=mask_2d, other=0.0)
    p1 = tl.load(p1_ptr + offs_d)
    p2 = tl.load(p2_ptr + offs_d)
    acc = t + p1[None, :] + p2[None, :]

    out = out_ptr + offs_r[:, None] * dim + offs_d[None, :]
    tl.store(out, acc, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # embedding table (parameter init)
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        # additive params, one per entry of the reference ParameterDict.
        # param1 is shared with the reference; param2 is registered the same
        # way so the whole op uses the reference's parameters.
        self.param_dict = nn.ParameterDict(param_dict)

    def forward(self, x):
        idx = x
        n_rows = idx.shape[0]
        dim = self.embedding_dim
        emb = self.embedding.weight
        device = emb.device

        p1 = self.param_dict["param1"]
        p2 = self.param_dict["param2"] if "param2" in self.param_dict \
            else torch.zeros(dim, device=device)

        out = torch.empty((n_rows, dim), dtype=emb.dtype, device=device)
        BLOCK_DIM = triton.next_power_of_2(dim)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
        _embedding_add_kernel[grid](emb, p1, p2, idx, out, n_rows, dim,
                                    BLOCK_ROWS=BLOCK_ROWS, BLOCK_DIM=BLOCK_DIM)
        return out
