import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_bn_kernel(
    w_ptr, g_ptr, b_ptr, out_ptr,
    idx_ptr,
    eps,
    N: tl.constexpr, C: tl.constexpr,
):
    # exact-shape kernel: full [N, C] tile, single program
    offs_n = tl.arange(0, N)
    offs_c = tl.arange(0, C)

    idx = tl.load(idx_ptr + offs_n)  # (N,)

    # gathered[N, C]: out[n,c] = w[idx[n], c]
    offs_nc = offs_n[:, None] * C + offs_c[None, :]
    vals = tl.load(w_ptr + idx[:, None] * C + offs_c[None, :])  # (N, C)

    # BatchNorm1d batch stats: reduce over N (axis 0), unbiased=False
    mean_c = tl.sum(vals, axis=0) / N            # (C,)
    diff = vals - mean_c[None, :]
    var_c = tl.sum(diff * diff, axis=0) / N      # (C,)

    inv_std = tl.rsqrt(var_c + eps)

    g = tl.load(g_ptr + offs_c)                  # (C,)
    bb = tl.load(b_ptr + offs_c)                 # (C,)

    out = (diff * inv_std[None, :]) * g[None, :] + bb[None, :]

    tl.store(out_ptr + offs_nc, out)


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
            idx, self._eps, N, C,
        )
        return out
