import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_syncbn_kernel(emb_ptr, idx_ptr, w_ptr, b_ptr, out_ptr,
                       C, BN_N: tl.constexpr, EPS: tl.constexpr):
    offs = tl.arange(0, BN_N)
    idx = tl.load(idx_ptr + offs)
    x = tl.load(emb_ptr + idx[None, :] * C + offs[:, None]).to(tl.float32)
    mean = tl.sum(x, 0) / BN_N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / BN_N
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = xc * rstd * tl.load(w_ptr + offs[:, None]) + tl.load(b_ptr + offs[:, None])
    tl.store(out_ptr + idx[None, :] * C + offs[:, None], y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        C = self.embedding.weight.shape[1]
        out = torch.zeros(x.shape[0], C, device=x.device, dtype=torch.float32)
        _emb_syncbn_kernel[(1,)](
            self.embedding.weight, x,
            self.sync_batch_norm.weight, self.sync_batch_norm.bias, out,
            C, 256, 1e-5)
        return out
