import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N1, K, N2,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  BS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N1

    # ---- fc1 (x @ w1^T + b1), fp32 accumulate, relu ----
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w1_ptr + offs_n[None, :] * K + offs_k[:, None]
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias1 = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = tl.maximum(acc + bias1[None, :], 0.0)

    # ---- softmax along hidden dim (each row), then hardtanh ----
    row_max = tl.max(acc, axis=1)
    e = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(e, axis=1)
    p = e / row_sum[:, None]
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    # ---- fc2 (p @ w2^T + b2), fp32 accumulate ----
    out_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(0, N1, BS):
        offs_ss = s + tl.arange(0, BS)
        ss_mask = offs_ss < N1
        pp = tl.where(ss_mask[None, :], p[:, s + tl.arange(0, BS)], 0.0)
        w2_ptrs = w2_ptr + offs_n[None, :] * N1 + offs_ss[:, None]
        w2 = tl.load(w2_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float32)
        out_acc += tl.sum(pp[:, :, None] * w2[None, :, :], axis=1)

    bias2 = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    out_acc = out_acc + bias2[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(out_ptrs, out_acc.to(x_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        grid = (triton.cdiv(M, 16), triton.cdiv(N2, 16))
        _fused_kernel[grid](x, w1, b1, w2, b2, out,
                            M, N1, K, N2,
                            BM=16, BN=16, BK=32, BS=32)
        return out
