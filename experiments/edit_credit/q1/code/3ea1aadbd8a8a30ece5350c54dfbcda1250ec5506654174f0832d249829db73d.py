import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
#   x (int token indices, arbitrary shape, numel = N)  ->  embedding(x) -> per-feature SyncBatchNorm
#
# Reference:  T[t,f] = W[x[t], f]   (T has shape (N, E_DIM));  then SyncBatchNorm(T) ==
# BatchNorm with no world-size factor, reducing over the token axis:
#     mean_f = mean_t T[t,f] ,  var_f = var_t T[t,f]  (biased, eps=1e-5)
#     out[t,f] = (T[t,f]-mean_f)*rstd_f*gamma_f + beta_f
#
# forward runs entirely in Triton.  All three kernels use the same COLUMN-MAJOR
# gather layout: tile element (f,n) is
#     T[t=f, c=n] = W[ idx[t=f], f ]
# gathered as  W + f*E_DIM + idx[f].  Reducing over axis 1 (the n / token axis)
# gives a per-feature reduction exactly as SyncBatchNorm requires.  Every load is
# fully masked (other=0.0), every store is contiguous in n, all math is fp32.
# ---------------------------------------------------------------------------


@triton.jit
def _mean_kernel(x2, W, MEAN, E_DIM, N, nf,
                 BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    # one program = one feature f ; MEAN[f] = (1/N) * sum_{t<N} W[x2[t], f]
    f = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    emask = offs_n < N
    idx = tl.load(x2 + f, mask=emask, other=0)
    T = tl.load(W + f * E_DIM + idx, mask=emask, other=0.0)
    MEAN[f] = tl.sum(T, axis=0) / nf


@triton.jit
def _var_kernel(x2, W, MEAN, VAR, E_DIM, N, nf,
                BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    # one program = one feature f ; VAR[f] = (1/N) * sum_{t<N} (T[t,f]-mean_f)^2
    f = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    emask = offs_n < N
    idx = tl.load(x2 + f, mask=emask, other=0)
    T = tl.load(W + f * E_DIM + idx, mask=emask, other=0.0)
    m = tl.load(MEAN + f)
    d = T - m
    VAR[f] = tl.sum(d * d, axis=0) / nf


@triton.jit
def _affine_kernel(x2, W, MEAN, VAR, GAMMA, BETA, OUT, E_DIM, N, eps,
                   BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    # one program = one feature f ; OUT[f*E_DIM + n] = (T[n,f]-mean_f)*rstd_f*gamma_f + beta_f
    f = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    emask = offs_n < N
    idx = tl.load(x2 + f, mask=emask, other=0)
    T = tl.load(W + f * E_DIM + idx, mask=emask, other=0.0)
    mean = tl.load(MEAN + f)
    var = tl.load(VAR + f)
    gamma = tl.load(GAMMA + f)
    beta = tl.load(BETA + f)
    rstd = gamma / tl.sqrt(var + eps)
    y = (T - mean) * rstd + beta
    tl.store(OUT + f * E_DIM + offs_n, y, mask=emask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
        self.bn_weight = nn.Parameter(torch.ones(sync_batch_norm_dim))
        self.bn_bias = nn.Parameter(torch.zeros(sync_batch_norm_dim))
        self.bn_eps = 1e-5

    def forward(self, x):
        device = x.device
        E_DIM = self.embedding_dim
        orig = x.shape
        N = x.numel()
        if N == 0:
            return torch.empty(tuple(orig) + (E_DIM,), device=device, dtype=torch.float32)
        x2 = x.reshape(-1).to(torch.int32).contiguous()

        BN = triton.next_power_of_2(N)
        BE = triton.next_power_of_2(E_DIM)
        MEAN = torch.empty((E_DIM,), device=device, dtype=torch.float32)
        VAR = torch.empty((E_DIM,), device=device, dtype=torch.float32)
        OUT = torch.empty((N, E_DIM), device=device, dtype=torch.float32)
        nf = float(N)

        _mean_kernel[(E_DIM,)](x2, self.weight, MEAN, E_DIM, N, nf, BLOCK_N=BN, BLOCK_E=BE)
        _var_kernel[(E_DIM,)](x2, self.weight, MEAN, VAR, E_DIM, N, nf, BLOCK_N=BN, BLOCK_E=BE)
        _affine_kernel[(E_DIM,)](x2, self.weight, MEAN, VAR, self.bn_weight, self.bn_bias,
                                 OUT, E_DIM, N, self.bn_eps, BLOCK_N=BN, BLOCK_E=BE)

        return OUT.reshape(tuple(orig) + (E_DIM,))
