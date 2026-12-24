import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(
    idx_ptr, emb_ptr, out_ptr,
    seq_len, emb_dim,
    BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr,
):
    # one program per embedding-dim block; sums the gathered embedding rows
    pid_e = tl.program_id(0)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < emb_dim

    acc = tl.zeros([BLOCK_E], dtype=tl.float32)
    for s in tl.static_range(BLOCK_S):
        if s < seq_len:
            i = tl.load(idx_ptr + s)
            row = i * emb_dim
            vals = tl.load(emb_ptr + row + e_offs, mask=e_mask, other=0.0)
            acc += vals

    tl.store(out_ptr + e_offs, acc, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        idx = x
        seq_len = idx.shape[0]
        emb_dim = self.embedding_dim
        emb_w = self.embedding.weight  # [input_dim, emb_dim]

        # gather + sum over sequence -> [emb_dim]
        sum_buf = torch.empty(emb_dim, device=idx.device, dtype=emb_w.dtype)
        BLOCK_S = 16
        BLOCK_E = 64
        grid_e = triton.cdiv(emb_dim, BLOCK_E)
        _gather_sum_kernel[(grid_e,)](
            idx, emb_w, sum_buf, seq_len, emb_dim,
            BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E,
        )

        # match reference linear exactly (fused bias) -> [1, hidden]
        return F.linear(sum_buf, self.linear.weight, self.linear.bias)
