import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, BIAS, OUT, M, N, K, BMc, BNc, BKc):
    """OUT[m,n] = relu(sum_k A[m,k]*W[n,k] + BIAS[n]);  A:(M,K) W:(N,K) OUT:(M,N)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BMc + tl.arange(0, BMc)
    rn = pid_n * BNc + tl.arange(0, BNc)
    rk = tl.arange(0, BKc)
    acc = tl.zeros((BMc, BNc), dtype=tl.float32)
    for k0 in range(0, K, BKc):
        ks = k0 + rk
        a = tl.load(A + rm[:, None] * K + ks[None, :]).to(tl.float32)
        b = tl.load(W + rn[:, None] * K + ks[None, :]).to(tl.float32)
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(BIAS + rn).to(tl.float32)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc.to(OUT.dtype.element_ty))


@triton.jit
def _row_any_pos(X, ANY, M, N, TN):
    m = tl.program_id(0)
    acc = tl.zeros((TN,), dtype=tl.int32)
    for j0 in range(0, N, TN):
        js = j0 + tl.arange(0, TN)
        v = tl.load(X + m * N + js).to(tl.float32)
        acc += tl.where(v > 0.0, 1, 0)
    any_row = tl.sum(acc, axis=0) > 0
    tl.store(ANY + m, any_row.to(tl.int8))


@triton.jit
def _finalize(X, ANY, OUT, M, N, TN):
    m = tl.program_id(0)
    any_row = tl.load(ANY + m).to(tl.int32) > 0
    for j0 in range(0, N, TN):
        js = j0 + tl.arange(0, TN)
        v = tl.load(X + m * N + js).to(tl.float32)
        val = tl.where(any_row, (v > 0.0), False)
        tl.store(OUT + m * N + js, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # Linear layers provide ref-identical (Kaiming-uniform) weights/biases.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        M, I = x.shape
        H = self.hidden_size
        dev = x.device
        x = x.contiguous().to(torch.float32)
        w1t = self.fc1.weight.t().contiguous()
        b1 = self.fc1.bias
        w2t = self.fc2.weight.t().contiguous()
        b2 = self.fc2.bias

        BM = 16
        BN = 16
        BK = 16
        TN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(H, BN))

        h1 = torch.empty((M, H), dtype=torch.float32, device=dev)
        h2 = torch.empty((M, H), dtype=torch.float32, device=dev)
        _gemm_relu[grid](x, w1t, b1, h1, M, H, I, BM, BN, BK)
        _gemm_relu[grid](h1, w2t, b2, h2, M, H, H, BM, BN, BK)

        any_row = torch.empty((M,), dtype=torch.int8, device=dev)
        out = torch.empty((M, H), dtype=torch.bool, device=dev)
        _row_any_pos[(M,)](h2, any_row, M, H, TN)
        _finalize[(M,)](h2, any_row, out, M, H, TN)
        return out
