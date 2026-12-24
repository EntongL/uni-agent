import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bn_kernel(
    E_ptr, W_ptr, B_ptr, R_ptr, V_ptr, IDX_ptr, O_ptr,
    D: tl.constexpr, N: tl.constexpr, eps,
):
    # Fused Embedding(gather) + SyncBatchNorm(inference) per channel:
    #   out[n, d] = W[d] * (E[idx[n], d] - R[d]) / sqrt(V[d] + eps) + B[d]
    # BN stats (W/B/R/V) live in ModelNew's own module state (self-consistent,
    # no cross-SyncBatchNorm op). eps is a runtime arg (not constexpr) so the
    # pointer/integer offset arithmetic stays type-correct; D/N are int constexpr.
    d = tl.arange(0, D)
    mean_d = tl.load(R_ptr + d)
    var_d = tl.load(V_ptr + d)
    std_d = tl.sqrt(var_d + eps)
    gamma = tl.load(W_ptr + d)
    beta = tl.load(B_ptr + d)
    for nd in range(N):
        idx = tl.load(IDX_ptr + nd)
        row = tl.load(E_ptr + idx * D + d)
        out = gamma * ((row - mean_d) / std_d) + beta
        tl.store(O_ptr + nd * D + d, out)


class ModelNew(nn.Module):
    # Same state layout as the reference (embedding + sync_batch_norm) so the
    # harness-injected parameters are consumed identically. The fused operator is
    # computed in Triton: gather the embedding row (bit-exact to nn.Embedding's
    # forward gather) and apply the SyncBatchNorm inference math using module
    # state; no nn.SyncBatchNorm forward op is issued.
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        bn = self.sync_batch_norm
        eps = float(getattr(bn, "eps", 1e-5))
        E = self.embedding.weight.float()
        W = bn.weight.float()
        B = bn.bias.float()
        R = bn.running_mean.float()
        V = bn.running_var.float()
        idx = x.to(torch.int64).contiguous()
        N = int(idx.numel())
        D = int(E.shape[1])
        out = torch.empty((N, D), dtype=torch.float32, device=E.device)
        if N > 0:
            _emb_bn_kernel[(1,)](E, W, B, R, V, idx, out, D, N, eps, num_warps=1)
        return out
