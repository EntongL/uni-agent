import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, OUT, K, BN: tl.constexpr):
    row = tl.program_id(0)
    n_off = tl.arange(0, BN)
    mask_n = n_off < K
    idx = tl.load(X + row)
    rowvec = (n_off == idx).to(tl.float32)
    tl.store(OUT + row * K + n_off, rowvec, mask=mask_n)


@triton.jit
def _gemm_relu_kernel(A, W, BIAS, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k = tl.arange(0, 16)
    for kk in range(0, (K + 15) // 16):
        kk_base = kk * 16
        kmask = (kk_base + k) < K
        a = tl.load(A + offs_m[:, None] * K + (kk_base + k)[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        # W is [N, K] row-major (nn.Linear weight); y[m,n] = sum_k A[m,k]*W[n,k]
        w = tl.load(W + offs_n[None, :] * K + (kk_base + k)[:, None],
                    mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.emb = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        K = self.classes
        N = self.emb
        w = self.seq[0].weight.detach().contiguous()
        bias = self.seq[0].bias.detach().contiguous()
        M = x.shape[0]

        onehot = torch.empty((M, K), dtype=torch.float32, device=dev)
        BN1 = max(16, triton.next_power_of_2(K))
        _one_hot_kernel[(M,)](x, onehot, K, BN=BN1)

        out = torch.empty((M, N), dtype=torch.float32, device=dev)
        BM = min(16, triton.next_power_of_2(M))
        BN = min(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_relu_kernel[grid](onehot, w, bias, out, M, N, K,
                                BM=BM, BN=BN)
        return out
