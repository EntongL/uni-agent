import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_gemm_relu_kernel(X, W, BIAS, OUT, M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, KC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KC)
    mask_m = offs_m < M
    mask_n = offs_n < N
    idx = tl.load(X + offs_m, mask=mask_m, other=-1)
    # one-hot row for this (row, K) tile: onehot[m, k] = (k == idx[m])
    onehot = (offs_k[None, :] == idx[:, None]).to(tl.float32)
    # W is [N, K] row-major (nn.Linear weight); y[m,n] = sum_k onehot[m,k]*W[n,k]
    w_tile = tl.load(W + offs_n[:, None] * K + offs_k[None, :], mask=mask_n[:, None], other=0.0)
    acc = tl.dot(onehot, tl.trans(w_tile))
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

        out = torch.empty((M, N), dtype=torch.float32, device=dev)
        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _onehot_gemm_relu_kernel[grid](x, w, bias, out, M, N, K,
                                       BM=BM, BN=BN, KC=K)
        return out
