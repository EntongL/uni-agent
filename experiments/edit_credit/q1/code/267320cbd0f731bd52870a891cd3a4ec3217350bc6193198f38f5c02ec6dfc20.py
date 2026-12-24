import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, W, BIAS, OUT,
                   B, N, K,
                   M: tl.constexpr, NOUT: tl.constexpr, NIN: tl.constexpr):
    pid = tl.program_id(0)
    n0 = (pid % NOUT) * M
    r0 = (pid // NOUT) * M
    rm = r0 + tl.arange(0, M)
    nm = n0 + tl.arange(0, M)
    mask_r = rm < B
    mask_n = nm < NIN

    acc = tl.zeros((M, M), dtype=tl.float32)
    for k0 in range(0, K, M):
        km = k0 + tl.arange(0, M)
        mask_k = km < K
        a = tl.load(A + rm[:, None] * K + km[None, :],
                    mask=mask_r[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        w = tl.load(W + nm[:, None] * K + km[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(a, tl.trans(w), acc)

    bias = tl.load(BIAS + nm, mask=mask_n, other=0.0).to(tl.float32)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    acc = tl.where(mask_r[:, None] & mask_n[None, :], acc, 0.0)
    tl.store(OUT + rm[:, None] * N + nm[None, :], acc, mask=mask_r[:, None] & mask_n[None, :])


@triton.jit
def _any_row_kernel(X, ANY, N, BM: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, BM)
    x = tl.load(X + row * N + pos, mask=pos < N, other=0.0).to(tl.float32)
    posneg = tl.sum(tl.where(x <= 0.0, 1, 0).to(tl.int64))
    tl.store(ANY + row, posneg == 0)


@triton.jit
def _mask_kernel(X, ANY, OUT, N, BM: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, BM)
    mask_pos = pos < N
    x = tl.load(X + row * N + pos, mask=mask_pos, other=0.0).to(tl.float32)
    anyv = tl.load(ANY + row)
    res = (x > 0.0) & anyv
    tl.store(OUT + row * N + pos, res, mask=mask_pos)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        dev = x.device
        B = x.shape[0]
        IN = self.input_size
        HID = self.hidden_size
        OUTN = self.hidden_size

        f32 = torch.float32
        X = x
        W1 = self.fc1.weight.detach().to(f32)
        B1 = self.fc1.bias.detach().to(f32)
        W2 = self.fc2.weight.detach().to(f32)
        B2 = self.fc2.bias.detach().to(f32)

        h = torch.empty((B, HID), device=dev, dtype=f32)
        x2 = torch.empty((B, OUTN), device=dev, dtype=f32)
        anyb = torch.empty((B,), device=dev, dtype=torch.bool)
        out = torch.empty((B, OUTN), device=dev, dtype=torch.bool)

        M = 16
        BM = 128
        _matmul_kernel[(B * HID // (M * M),)](X, W1, B1, h, B, HID, IN, M=M, NOUT=HID // M, NIN=HID)
        _matmul_kernel[(B * OUTN // (M * M),)](h, W2, B2, x2, B, OUTN, HID, M=M, NOUT=OUTN // M, NIN=OUTN)
        _any_row_kernel[(B,)](x2, anyb, OUTN, BM=BM)
        _mask_kernel[(B,)](x2, anyb, out, OUTN, BM=BM)
        return out
