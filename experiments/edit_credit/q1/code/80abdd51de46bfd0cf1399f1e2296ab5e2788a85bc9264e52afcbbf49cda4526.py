import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_bn_kernel(
    w_ptr, g_ptr, b_ptr, out_ptr,
    idx_ptr,
    N, C,
    eps,
):
    # single program: N<=256, C<=1024 (shapes here N=16, C=64)
    offs_n = tl.arange(0, 256)
    offs_c = tl.arange(0, 1024)
    n_mask = offs_n < N
    c_mask = offs_c < C

    idx = tl.load(idx_ptr + offs_n, mask=n_mask, other=0)  # (N,)

    # gathered[N, C]: out[n,c] = w[idx[n], c]
    mask2 = n_mask[:, None] & c_mask[None, :]
    vals = tl.load(w_ptr + idx[:, None] * C + offs_c[None, :], mask=mask2, other=0.0)

    # BatchNorm1d batch stats: reduce over N (axis 0), unbiased=False
    mean_c = tl.sum(vals, axis=0) / N            # (C,)
    diff = vals - mean_c[None, :]
    var_c = tl.sum(diff * diff, axis=0) / N      # (C,)

    inv_std = tl.rsqrt(var_c + eps)

    g = tl.load(g_ptr + offs_c, mask=c_mask, other=0.0)   # (C,)
    bb = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0)  # (C,)

    out = (diff * inv_std[None, :]) * g[None, :] + bb[None, :]

    offs_nc = offs_n[:, None] * C + offs_c[None, :]
    tl.store(out_ptr + offs_nc, out, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.bn = nn.BatchNorm1d(sync_batch_norm_dim)
        self.bn.weight.data = self.bn.weight.data.contiguous()
        self.bn.bias.data = self.bn.bias.data.contiguous()
        self._eps = float(self.bn.eps)

    def forward(self, x):
        w = self.embedding.weight  # (V, C)
        N = x.shape[0]
        C = w.shape[1]
        idx = x.reshape(-1).contiguous()
        out = torch.empty((N, C), device=w.device, dtype=w.dtype)

        _embed_bn_kernel[(1,)](
            w, self.bn.weight, self.bn.bias, out,
            idx, N, C, self._eps,
        )
        return out
