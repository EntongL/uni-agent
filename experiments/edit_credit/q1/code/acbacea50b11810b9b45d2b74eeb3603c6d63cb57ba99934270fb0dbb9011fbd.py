import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(
    X, W1, B1, W2, B2, Out,
    M, H, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # X: [M, K], W1: [H, K], B1: [H]
    # W2: [N, H], B2: [N]
    # Out: [M, N]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # hidden = X @ W1.T + B1   (full H)
    # out = hidden @ W2.T + B2
    # out[m, n] = sum_h (sum_k X[m,k]*W1[h,k] + B1[h]) * W2[n,h] + B2[n]
    #          = sum_h sum_k X[m,k]*W1[h,k]*W2[n,h] + sum_h B1[h]*W2[n,h] + B2[n]

    # Term 1: sum over h and k of X[m,k] * W1[h,k] * W2[n,h]
    # Compute hidden tile [BM, H] then contract with W2
    # We loop over h in tiles of BH, accumulating.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h0 in range(0, H, BK):
        offs_h = h0 + tl.arange(0, BK)
        h_mask = offs_h < H
        # x: [BM, K]
        x_ptrs = X + (offs_m[:, None] * K) + tl.arange(0, K)[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        # w1 tile: [BK(h), K]
        w1_ptrs = W1 + (offs_h[:, None] * K) + tl.arange(0, K)[None, :]
        w1 = tl.load(w1_ptrs, mask=h_mask[:, None], other=0.0)
        # hidden_tile = x @ w1.T  -> [BM, BK]
        hidden_tile = tl.dot(x, tl.trans(w1))
        # w2 tile: [BN(n), BK(h)]
        w2_ptrs = W2 + (offs_n[None, :] * H) + offs_h[:, None]
        w2 = tl.load(w2_ptrs, mask=h_mask[:, None], other=0.0)
        # accumulate hidden_tile @ w2 -> [BM, BN]
        acc += tl.dot(hidden_tile, w2)

    # Term 2: sum_h B1[h] * W2[n, h]  -> [BN]
    bias_acc = tl.zeros((BN,), dtype=tl.float32)
    for h0 in range(0, H, BK):
        offs_h = h0 + tl.arange(0, BK)
        h_mask = offs_h < H
        b1 = tl.load(B1 + offs_h, mask=h_mask, other=0.0)
        w2_ptrs = W2 + (offs_n[None, :] * H) + offs_h[:, None]
        w2 = tl.load(w2_ptrs, mask=h_mask[:, None], other=0.0)
        bias_acc += tl.sum(w2 * b1[:, None], axis=0)

    b2 = tl.load(B2 + offs_n, mask=n_mask, other=0.0)
    acc += (bias_acc + b2)[None, :]

    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M = x.shape[0]
        dev = x.device
        out = torch.empty((M, self.output_size), device=dev, dtype=torch.float32)
        BM, BN, BK = 64, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(self.output_size, BN),)
        _fused_mlp_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, self.hidden_size, self.output_size, self.input_size,
            BM=BM, BN=BN, BK=BK,
        )
        return out
