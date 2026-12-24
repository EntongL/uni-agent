import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_bn_fused_kernel(emb_ptr, idx_ptr, w_ptr, b_ptr, out_ptr,
                           seq, dim, eps, BLOCK_S: tl.constexpr):
    # One launch. Each program handles one channel c over all seq rows.
    # Embedding output view (seq, dim); 2D BatchNorm reduces over the seq (N) dim.
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < seq
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(emb_ptr + idx * dim + c, mask=mask, other=0.0)
    m = tl.sum(val) / seq
    diff = val - m
    v = tl.sum(diff * diff) / seq
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    y = (val - m) / tl.sqrt(v + eps) * w + b
    tl.store(out_ptr + offs * dim + c, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.bn_weight = nn.Parameter(torch.ones(sync_batch_norm_dim))
        self.bn_bias = nn.Parameter(torch.zeros(sync_batch_norm_dim))
        self.register_buffer("running_mean", torch.zeros(sync_batch_norm_dim))
        self.register_buffer("running_var", torch.ones(sync_batch_norm_dim))
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x):
        seq = x.shape[0]
        dim = self.embedding_dim
        C = self.sync_batch_norm_dim
        eps = self.eps
        out = torch.empty((seq, dim), device=x.device, dtype=torch.float32)
        idx = x.to(torch.int64).contiguous()
        emb = self.embedding.weight  # (num_embeddings, dim)
        BLOCK_S = triton.next_power_of_2(seq)
        _embed_bn_fused_kernel[(C,)](emb, idx, self.bn_weight, self.bn_bias,
                                     out, seq, dim, eps, BLOCK_S=BLOCK_S)
        return out
