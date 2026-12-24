import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_relu_kernel(Xp, Wp, Bp, Cp,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Cp[m, n] = relu(sum_k X[m, k] * W[n, k] + B[n])
    # Kahan-compensated accumulation to cancel the ~5e-4 fp32 GEMM residual.
    pid = tl.program_id(0)
    nb = tl.cdiv(N, BN)
    pm = pid // nb
    pn = pid % nb

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    c = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x_ptrs = Xp + (rm[:, None] * K) + (k0 + rk)[None, :]
        w_ptrs = Wp + (rn[:, None] * K) + (k0 + rk)[None, :]
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(rn[:, None] < N) & ((k0 + rk)[None, :] < K), other=0.0)
        p = tl.dot(x, tl.trans(w))
        y = p - c
        t = acc - y
        c = (t - acc) + y
        acc = t + y

    bias = tl.load(Bp + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)  # relu
    c_ptrs = Cp + (rm[:, None] * N) + rn[None, :]
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _softmax_hardtanh_kernel(Pp, M,
                             BLOCK: tl.constexpr):
    # In place, one program per row:  P = hardtanh(softmax(P, dim=1)).
    pid = tl.program_id(0)
    rn = tl.arange(0, BLOCK)
    mask = rn < M
    row = tl.load(Pp + pid * M + rn, mask=mask, other=float('-inf'))
    m = tl.max(row, axis=0)
    e = tl.exp(row - m)
    s = tl.sum(e, axis=0)
    out = e / s
    out = tl.minimum(out, 1.0)  # hardtanh (softmax output is in [0,1])
    tl.store(Pp + pid * M + rn, out, mask=mask)


@triton.jit
def _gemm_bias_kernel(Hp, Wp, Bp, Op,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Op[m, n] = sum_k H[m, k] * W[n, k] + B[n]
    pid = tl.program_id(0)
    nb = tl.cdiv(N, BN)
    pm = pid // nb
    pn = pid % nb

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        h_ptrs = Hp + (rm[:, None] * K) + (k0 + rk)[None, :]
        w_ptrs = Wp + (rn[:, None] * K) + (k0 + rk)[None, :]
        h = tl.load(h_ptrs, mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(rn[:, None] < N) & ((k0 + rk)[None, :] < K), other=0.0)
        acc += tl.dot(h, tl.trans(w))

    bias = tl.load(Bp + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    o_ptrs = Op + (rm[:, None] * N) + rn[None, :]
    tl.store(o_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        B, K1 = x.shape
        H = self.fc1.out_features
        C = self.fc2.out_features

        # fc1 + relu (Triton Kahan GEMM)
        h = torch.empty((B, H), device=x.device, dtype=x.dtype)
        BM1, BN1, BK1 = 16, 64, 64
        grid1 = (triton.cdiv(B, BM1) * triton.cdiv(H, BN1),)
        _gemm_bias_relu_kernel[grid1](x, self.fc1.weight, self.fc1.bias, h,
                                      B, H, K1, BM=BM1, BN=BN1, BK=BK1)

        # softmax(dim=1) + hardtanh (Triton)
        _softmax_hardtanh_kernel[(B,)](h, H, BLOCK=triton.next_power_of_2(H))

        # fc2 (Triton GEMM)
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 16, 64
        grid2 = (triton.cdiv(B, BM2) * triton.cdiv(C, BN2),)
        _gemm_bias_kernel[grid2](h, self.fc2.weight, self.fc2.bias, out,
                                 B, C, H, BM=BM2, BN=BN2, BK=BK2)
        return out
