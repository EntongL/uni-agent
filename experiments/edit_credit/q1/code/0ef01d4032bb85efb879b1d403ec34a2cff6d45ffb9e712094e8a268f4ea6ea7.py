import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bn_kernel(emb_ptr, idx_ptr, weight_ptr, bias_ptr, out_ptr,
                   C, N, eps):
    c = tl.program_id(0)
    offs_n = tl.arange(0, N)
    rows = tl.load(idx_ptr + offs_n)
    offs = rows[:, None] * C + offs_n[None, :] + c
    x = tl.load(emb_ptr + offs).to(tl.float32)
    mean = tl.sum(x, 1) / N
    xc = x - mean
    var = tl.sum(xc * xc, 1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    y = xc * rstd * w + b
    tl.store(out_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        device = x.device
        N = x.shape[0]
        C = self.embedding.weight.shape[1]
        eps = 1e-5
        out = torch.empty(N, C, device=device, dtype=torch.float32)
        _emb_bn_kernel[(C,)](
            self.embedding.weight, x,
            self.sync_batch_norm.weight, self.sync_batch_norm.bias, out,
            C, N, eps)
        return out
