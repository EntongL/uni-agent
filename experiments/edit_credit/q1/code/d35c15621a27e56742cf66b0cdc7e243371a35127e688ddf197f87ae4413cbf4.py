import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_var_kernel(emb_ptr, idx_ptr, mean_ptr, var_ptr,
                     seq, dim, BLOCK_S: tl.constexpr):
    # channel c: reduce over the seq rows (N dim of the 2D batch-norm)
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < seq
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(emb_ptr + idx * dim + c, mask=mask, other=0.0)
    m = tl.sum(val) / seq
    diff = val - m
    v = tl.sum(diff * diff) / seq
    tl.store(mean_ptr + c, m)
    tl.store(var_ptr + c, v)


@triton.jit
def _bn_forward_kernel(emb_ptr, idx_ptr, w_ptr, b_ptr, mean_ptr, var_ptr,
                       out_ptr, seq, dim, eps, BLOCK_S: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < seq
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(emb_ptr + idx * dim + c, mask=mask, other=0.0)
    m = tl.load(mean_ptr + c)
    v = tl.load(var_ptr + c)
    y = (val - m) / tl.sqrt(v + eps) * tl.load(w_ptr + c) + tl.load(b_ptr + c)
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

        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        BLOCK_S = triton.next_power_of_2(seq)
        _mean_var_kernel[(C,)](emb, idx, mean, var, seq, dim, BLOCK_S=BLOCK_S)
        _bn_forward_kernel[(C,)](emb, idx, self.bn_weight, self.bn_bias,
                                 mean, var, out, seq, dim, eps, BLOCK_S=BLOCK_S)
        with torch.no_grad():
            m = self.momentum
            self.running_var.mul_(1 - m).addcmul_(var, value=m)
            self.running_mean.mul_(1 - m).add_(mean)
        return out
