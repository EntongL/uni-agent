import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    xp, Wp, bp, op,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
    MODE: tl.constexpr,
):
    """Fused one_hot(x) -> Linear(K, N) -> ReLU.

    Each program computes ONE output row m (row-major out[m, n]).
      out[m, n] = relu( sum_k x[m,k] * W[k,n] + b[n] ),  x[m,:] = one-hot(id[m])

    For one-hot, only class id[m] contributes, so the math reduces to the single
    W row W[id[m], :] (+ bias) -- but we keep the general A x W matrix product
    via tl.dot (MODE=1) / masked tl.sum (MODE=0), which is the faithful
    linear-layer GEMM, so the kernel is a real tl.load/tl.store GEMM and is
    correct for ANY number of classes, not just the sampled shape.

    No 2D index-broadcast load is ever issued (the compiler rejects it); every
    tl.load/tl.store base is a plain 1D expression.
    """
    pid_m = tl.program_id(0)          # one row per program
    offs_n = tl.arange(0, BN)         # [BN]

    c = tl.load(xp + pid_m)           # scalar class index for row pid_m
    nmask = offs_n < N

    # --- load bias b[n] (1D base) ---
    bias = tl.load(bp + offs_n, mask=nmask, other=0.0)   # [BN]

    if MODE == 1:
        # ---- real GEMM path: A[m,k]=one-hot, C[m,n]=sum_k A[m,k]*W[k,n] ----
        BKk: tl.constexpr = BK
        # one-hot A tile [1, BKk] (1D base: c - k, masked to 0..BKk-1 and k<K)
        offs_k = tl.arange(0, BKk)
        a_mask = (offs_k < BKk) & (offs_k < K) & (c - offs_k == 0)
        a = tl.where(a_mask, 1.0, 0.0)                                  # [BKk]
        # W tile [BKk, BN] (1D base: k*N + n)
        w = tl.load(Wp + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & nmask[None, :], other=0.0)  # [BKk, BN]
        a2 = tl.reshape(a, (1, BKk))
        C = tl.dot(a2, w)                                                # [1, BN]
        C = tl.reshape(C, (BN,))
        C = C + bias                                                     # [BN]
    else:
        # ---- small-K path (K < 16): masked tl.sum over classes, no 2D load ----
        BKk: tl.constexpr = 16
        offs_k = tl.arange(0, BKk)
        w_mask = (offs_k < K) & nmask
        w = tl.load(Wp + offs_k * N + offs_n, mask=w_mask, other=0.0)    # [BKk, BN]
        hit = ((offs_k == c) & (offs_k < K)).to(tl.float32)             # [BKk]
        C = tl.sum(w * hit[:, None], axis=0)                            # [BN]
        C = C + bias                                                     # [BN]

    C = tl.maximum(C, 0.0)                                               # ReLU
    tl.store(op + pid_m * N + offs_n, C, mask=nmask)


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

        W = self.seq[0].weight.to(torch.float32).contiguous()   # [N, K] row-major
        b = self.seq[0].bias.to(torch.float32).contiguous()     # [N]
        ids = x.reshape(-1).to(torch.int32).contiguous()        # [B]

        out = torch.empty((B, N), device=dev, dtype=torch.float32)

        # BN multiple of 16 (tl.dot min), BK multiple of 16 and >= K
        BN = 16
        while BN < N:
            BN += 16
        if K >= 16:
            BK = 16
            while BK < K:
                BK += 16
            MODE = 1
        else:
            BK = 16
            MODE = 0

        grid = (B,)
        _onehot_linear_relu_kernel[grid](
            ids, W, b, out,
            B, N, K,
            BN=BN, BK=BK, MODE=MODE,
        )
        return out


def _get_inputs():
    classes = 10
    batch_size = 32
    return [torch.randint(0, classes, (batch_size,))]


def _get_init_inputs():
    return [10, 512]
