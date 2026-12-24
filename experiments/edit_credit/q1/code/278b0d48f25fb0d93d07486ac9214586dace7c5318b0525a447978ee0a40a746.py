import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, C,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # ---- fc1 + relu: acc1[m, n] = relu(x @ w1.T + b1) ----
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_off = k + offs_k
        k_mask = k_off < K
        a = tl.load(x_ptr + offs_m[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w1_ptr + offs_n[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc1 = tl.dot(a, tl.trans(b), acc1)
    bias1 = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    acc1 = acc1 + bias1[None, :]
    acc1 = tl.maximum(acc1, 0.0)

    # ---- softmax along N (full hidden dim, BN == N) ----
    row_max = tl.max(acc1, axis=1)
    exp = tl.exp(acc1 - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    p = exp / denom[:, None]
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)  # hardtanh

    # ---- fc2: out[m, c] = p @ w2.T + b2 ----
    offs_c = tl.arange(0, BC)
    c_mask = offs_c < C
    acc2 = tl.zeros((BM, BC), dtype=tl.float32)
    for n in range(0, N, BN):
        nn_off = n + offs_n
        nn_mask = nn_off < N
        pp = tl.where(nn_mask[None, :], p, 0.0)
        c2 = tl.load(w2_ptr + offs_c[:, None] * N + nn_off[None, :],
                     mask=c_mask[:, None] & nn_mask[None, :], other=0.0)
        acc2 = tl.dot(pp, tl.trans(c2), acc2)
    bias2 = tl.load(b2_ptr + offs_c, mask=c_mask, other=0.0)
    acc2 = acc2 + bias2[None, :]

    tl.store(out_ptr + offs_m[:, None] * C + offs_c[None, :], acc2,
             mask=m_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        C = self.num_classes
        x = x.contiguous()

        out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        BM = 16
        BN = N  # full hidden dim per program so softmax sees the whole row
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_mlp[grid](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            M, N, K, C,
            BM=BM, BN=BN, BK=32, BC=triton.next_power_of_2(C),
            num_warps=8,
        )
        return out
