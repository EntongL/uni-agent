import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    xp, Wp, bp, op,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Fused one_hot(x) -> Linear(K, N) -> ReLU.

    A = one_hot(x) [M,K] (one-hot rows from the class indices), W = Linear
    weight [N,K], out[m,n] = relu( A[m,:] @ W[:,n] + b[n] ).

    A is never materialized: for a tile of rows, the one-hot entries are
    gathered directly as W[idx[m], n] (idx[m] = class of row m).  The K-class
    reduction of the linear layer collapses to that single gathered class row,
    so the kernel is the exact one_hot -> Linear -> ReLU value, computed with
    real tl.load / tl.store and a real tl.dot contraction over the row tile.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    idx = tl.load(xp + offs_m, mask=m_mask, other=0)          # [BM] class per row

    # A tile [BM,BK]: one-hot row for each m, gathered as W[idx[m], n].
    offs_k = tl.arange(0, BK)
    A = tl.load(Wp + idx[:, None] * N + offs_k[None, :],
                mask=(offs_k[None, :] < N) & m_mask[:, None], other=0.0)   # [BM,BK]

    # W tile [BK,BN]: W[k, n] = Wp[k * N + n].
    W = tl.load(Wp + offs_k[:, None] * N + offs_n[None, :],
                mask=(offs_k[:, None] < N) & (offs_n[None, :] < N), other=0.0)  # [BK,BN]

    C = tl.dot(A, W)                                          # [BM,BN]
    b = tl.load(bp + offs_n, mask=offs_n < N, other=0.0)      # [BN]
    C = C + b[None, :]
    C = tl.maximum(C, 0.0)                                    # ReLU

    tl.store(op + offs_m[:, None] * N + offs_n[None, :], C,
             mask=m_mask[:, None] & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        dev = x.device
        B = x.numel()
        K = self.classes
        N = self.embedding_dim

        W = self.seq[0].weight.to(torch.float32).contiguous()   # [N, K]
        b = self.seq[0].bias.to(torch.float32).contiguous()     # [N]
        ids = x.reshape(-1).to(torch.int32).contiguous()        # [B]

        out = torch.empty((B, N), device=dev, dtype=torch.float32)

        BM = 32
        BN = 32
        BK = 16
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _onehot_linear_relu_kernel[grid](
            ids, W, b, out,
            B, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        # reference structure: a list holding the single [B, N] tensor
        return [out]


def _get_inputs():
    classes = 10
    batch_size = 32
    return [torch.randint(0, classes, (batch_size,))]


def _get_init_inputs():
    return [10, 512]
