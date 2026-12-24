import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bn_kernel(
    E_ptr,          # *f32  embedding weight, shape [V, D]
    W_ptr,          # *f32  BN weight,   shape [D]
    B_ptr,          # *f32  BN bias,     shape [D]
    R_ptr,          # *f32  running mean, shape [D]
    V_ptr,          # *f32  running var,  shape [D]
    IDX_ptr,        # *i64  input indices, shape [N]
    O_ptr,          # *f32  output, shape [N, D]
    N,
    D,
    eps: tl.constexpr,
):
    d = tl.arange(0, D)
    mean_d = tl.load(R_ptr + d)
    var_d = tl.load(V_ptr + d)
    std_d = tl.sqrt(var_d + eps)
    gamma = tl.load(W_ptr + d)
    beta = tl.load(B_ptr + d)

    for nd in tl.static_range(N):
        idx = tl.load(IDX_ptr + nd)
        row = tl.load(E_ptr + idx * D + d)
        xhat = (row - mean_d) / std_d
        out = gamma * xhat + beta
        tl.store(O_ptr + nd * D + d, out)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        bn = self.sync_batch_norm
        eps = float(getattr(bn, "eps", 1e-5))

        w = self.embedding.weight
        E = w.contiguous().to(torch.float32)
        W = bn.weight.contiguous().to(torch.float32)
        B = bn.bias.contiguous().to(torch.float32)
        R = bn.running_mean.contiguous().to(torch.float32)
        V = bn.running_var.contiguous().to(torch.float32)

        x = x.contiguous()
        D = int(w.shape[1])
        N = int(x.shape[0])
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)

        _emb_bn_kernel[(1,)](
            E, W, B, R, V, x, out,
            N, D,
            eps=eps,
            num_warps=1,
        )
        return out
