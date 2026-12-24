import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(X, W1, B1, W2, B2, P, OUT,
                      M, N, H, C,
                      BM: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_h = tl.arange(0, BH)          # full hidden dimension (row softmax needs it all)
    offs_c = tl.arange(0, BN)          # full output dimension (C <= BN here)
    mask_m = offs_m < M
    mask_c = offs_c < C

    # --- fc1: x @ W1^T + b1, then ReLU -> hidden [BM, BH] ---
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    for k in range(0, N, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * N + offs_k[None, :],
                    mask=mask_m[:, None])
        b = tl.load(W1 + offs_h[:, None] * N + offs_k[None, :])
        acc1 += tl.dot(a, tl.trans(b))
    bias1 = tl.load(B1 + offs_h)
    acc1 = acc1 + bias1[None, :]
    h = tl.maximum(acc1, 0.0)  # ReLU

    # --- row softmax over the hidden dimension (axis=1) ---
    row_max = tl.max(h, axis=1)
    row_max = tl.where(row_max == -float('inf'), 0.0, row_max)
    e = tl.exp(h - row_max[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]

    # --- Hardtanh: clip to [-1, 1] (softmax already in [0,1]) ---
    p = tl.minimum(p, 1.0)
    p = tl.maximum(p, -1.0)

    # --- stash p to global memory so fc2 can read it in BK-wide K chunks ---
    tl.store(P + offs_m[:, None] * H + offs_h[None, :], p,
             mask=mask_m[:, None])

    # --- fc2: p @ W2^T + b2 -> out [BM, BN], K-chunked over hidden dim ---
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, H, BK):
        offs_k = k + tl.arange(0, BK)
        pk = tl.load(P + offs_m[:, None] * H + offs_k[None, :],
                     mask=mask_m[:, None])
        wk = tl.load(W2 + offs_c[:, None] * H + offs_k[None, :],
                     mask=mask_c[:, None])
        acc2 += tl.dot(pk, tl.trans(wk))
    bias2 = tl.load(B2 + offs_c, mask=mask_c)
    acc2 = acc2 + bias2[None, :]

    tl.store(OUT + offs_m[:, None] * C + offs_c[None, :], acc2,
             mask=mask_m[:, None] & mask_c[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        H = self.hidden_size
        C = self.num_classes

        out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        p = torch.empty((M, H), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, 16),)
        _fused_mlp_kernel[grid](
            x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
            p, out,
            M, N, H, C, BM=16, BN=16, BH=H, BK=16)

        return out.to(x.dtype)
