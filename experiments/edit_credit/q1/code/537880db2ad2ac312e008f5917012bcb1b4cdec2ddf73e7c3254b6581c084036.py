import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(Xp, Wp, Bp, Cp,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Cp[m, n] = sum_k X[m, k] * W[n, k] + B[n]
    pid = tl.program_id(0)
    nb = tl.cdiv(N, BN)
    pm = pid // nb
    pn = pid % nb

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x_ptrs = Xp + (rm[:, None] * K) + (k0 + rk)[None, :]
        w_ptrs = Wp + (rn[:, None] * K) + (k0 + rk)[None, :]
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(rn[:, None] < N) & ((k0 + rk)[None, :] < K), other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bp + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    c_ptrs = Cp + (rm[:, None] * N) + rn[None, :]
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _softmax_kernel(Pp, M,
                    BN: tl.constexpr):
    # softmax along dim=1 (columns), one program per row
    pid = tl.program_id(0)
    rn = tl.arange(0, BN)
    mask = rn < M
    row = tl.load(Pp + pid * M + rn, mask=mask, other=float('-inf'))
    m = tl.max(row, axis=0)
    e = tl.exp(row - m)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(Pp + pid * M + rn, out, mask=mask)


@triton.jit
def _relu_hardtanh_kernel(Pp, N,
                          BLOCK: tl.constexpr):
    # in-place: P = hardtanh(relu(P)), one program per row
    pid = tl.program_id(0)
    rn = tl.arange(0, BLOCK)
    mask = rn < N
    p = tl.load(Pp + pid * N + rn, mask=mask, other=0.0)
    p = tl.maximum(p, 0.0)
    p = tl.minimum(p, 1.0)
    tl.store(Pp + pid * N + rn, p, mask=mask)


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

        # fc1: h = relu(x @ W1.T + b1)
        h = torch.empty((B, H), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 64, 64
        grid1 = (triton.cdiv(B, BM) * triton.cdiv(H, BN),)
        _gemm_kernel[grid1](x, self.fc1.weight, self.fc1.bias, h,
                            B, H, K1, BM=BM, BN=BN, BK=BK)

        # softmax along dim=1
        _softmax_kernel[(B,)](h, H, BN=triton.next_power_of_2(H))

        # hardtanh in place
        _relu_hardtanh_kernel[(B,)](h, H, BLOCK=triton.next_power_of_2(H))

        # fc2: out = h @ W2.T + b2
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 16, 64
        grid2 = (triton.cdiv(B, BM2) * triton.cdiv(C, BN2),)
        _gemm_kernel[grid2](h, self.fc2.weight, self.fc2.bias, out,
                            B, C, H, BM=BM2, BN=BN2, BK=BK2)
        return out
