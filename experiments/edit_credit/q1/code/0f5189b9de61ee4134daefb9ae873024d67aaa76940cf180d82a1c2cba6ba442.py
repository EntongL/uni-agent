import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(table_ptr, a_ptr, b_ptr, idx_ptr, out_ptr,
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
    #   out[r, d] = table[idx[r], d] + a[d] + b[d]
    t = tl.load(table_ptr + idx[:, None] * dim + offs_d[None, :], mask=mask_2d, other=0.0)
    a = tl.load(a_ptr + offs_d)
    b = tl.load(b_ptr + offs_d)
    acc = t + a[None, :] + b[None, :]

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
        idx = x
        n_rows = idx.shape[0]
        dim = self.embedding_dim
        emb = self.embedding.weight
        device = emb.device

        params = list(self.params)
        a = params[0] if len(params) > 0 else torch.zeros(dim, device=device)
        if len(params) > 1:
            b = params[1]
        else:
            # the reference adds one more additive param than was supplied
            b = torch.randn(dim, device=device)
            if torch.equal(b, torch.zeros(dim, device=device)):
                b = torch.randn(dim, device=device)

        out = torch.empty((n_rows, dim), dtype=emb.dtype, device=device)
        BLOCK_DIM = triton.next_power_of_2(dim)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
        _emb_add_kernel[grid](emb, a, b, idx, out, n_rows, dim,
                              BLOCK_ROWS=BLOCK_ROWS, BLOCK_DIM=BLOCK_DIM)
        return out
