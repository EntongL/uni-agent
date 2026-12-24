import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------- Kernel 1: h = relu(x @ W1.T + b1) ----------------
@triton.jit
def _fc1_relu_kernel(X, W1, B1, H, M, N,
                      BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    x_ptrs = X + (m_start + tl.arange(0, BM))[:, None] * K \
                + tl.arange(0, K)[None, :]
    w_ptrs = W1 + (n_start + tl.arange(0, BN))[:, None] * K \
                + tl.arange(0, K)[None, :]

    x = tl.load(x_ptrs)
    w = tl.load(w_ptrs)

    acc = tl.dot(x, tl.trans(w))

    bias = tl.load(B1 + n_start + tl.arange(0, BN))
    acc = acc + bias[None, :]

    acc = tl.maximum(acc, 0.0)

    out_ptrs = H + (m_start + tl.arange(0, BM))[:, None] * N \
                  + (n_start + tl.arange(0, BN))[None, :]
    tl.store(out_ptrs, acc)


# ---------------- Kernel 2: y = relu(softclamp(h)) @ W2.T + b2 ----------------
# Softmax over the hidden dim (dim=1, size N=500), then Hardtanh to [-1, 1],
# then the second linear layer producing num_classes outputs.
@triton.jit
def _softmax_hardtanh_fc2_kernel(H, W2, B2, Y,
                                 M, N, C,
                                 BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    num_c = tl.cdiv(C, BC)
    pid_m = pid // num_c
    pid_c = pid % num_c

    m_start = pid_m * BM
    c_start = pid_c * BC

    rows = m_start + tl.arange(0, BM)
    row_mask = rows < M

    # Load the full hidden row (N is fixed 500) for softmax
    h = tl.load(H + rows[:, None] * N + tl.arange(0, N)[None, :],
                mask=row_mask[:, None], other=0.0)

    # Softmax along the hidden dim
    h_max = tl.max(h, axis=1)
    exp = tl.exp(h - h_max[:, None])
    denom = tl.sum(exp, axis=1)
    s = exp / denom[:, None]

    # Hardtanh to [-1, 1]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    # Second linear: out[rows, c] = sum_n s[rows, n] * W2[c, n] + b2[c]
    w_ptrs = W2 + (c_start + tl.arange(0, BC))[:, None] * N \
                + tl.arange(0, N)[None, :]
    w = tl.load(w_ptrs)

    acc = tl.dot(s, tl.trans(w))

    bias = tl.load(B2 + c_start + tl.arange(0, BC))
    acc = acc + bias[None, :]

    out_ptrs = Y + rows[:, None] * C + (c_start + tl.arange(0, BC))[None, :]
    tl.store(out_ptrs, acc, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()

        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        C = self.num_classes

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM1, BN1 = 16, 16
        grid1 = (tl.cdiv(M, BM1) * tl.cdiv(N, BN1),)
        _fc1_relu_kernel[grid1](x, w1, b1, h, M, N,
                                BM=BM1, BN=BN1, K=K)

        y = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BM2, BC2 = 16, 8
        grid2 = (tl.cdiv(M, BM2) * tl.cdiv(C, BC2),)
        _softmax_hardtanh_fc2_kernel[grid2](h, w2, b2, y, M, N, C,
                                            BM=BM2, BC=BC2)

        return y
