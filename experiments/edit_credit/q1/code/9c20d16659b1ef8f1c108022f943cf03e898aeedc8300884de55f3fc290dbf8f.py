import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _act_kernel(X, W1, B1, W2, B2, Y,
                M, N, P,
                BM: tl.constexpr, BN: tl.constexpr,
                NIN: tl.constexpr, NHID: tl.constexpr, NOUT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, NIN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # ---- fc1: X @ W1^T + B1  (N = NHID columns) ----
    x_ptrs = X + offs_m[:, None] * NIN + offs_k[None, :]
    w1_ptrs = W1 + offs_n[:, None] * NIN + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, NIN, 64):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w1_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += 64
        w1_ptrs += 64
    b1 = tl.load(B1 + offs_n, mask=mask_n, other=0.0)
    acc += b1[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)

    # Softmax over hidden dim (N == NHID)
    row_max = tl.max(acc, axis=1)
    e = tl.exp(acc - row_max[:, None])
    denom = tl.sum(e, axis=1)
    acc = e / denom[:, None]

    # Hardtanh (-1, 1)
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)

    # ---- fc2: act @ W2^T + B2  (P = NOUT columns) ----
    offs_p = tl.arange(0, NOUT)
    mask_p = offs_p < P
    w2_ptrs = W2 + offs_p[:, None] * NHID + offs_n[None, :]
    w2 = tl.load(w2_ptrs, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
    acc2 = tl.dot(acc, tl.trans(w2))
    b2 = tl.load(B2 + offs_p, mask=mask_p, other=0.0)
    acc2 += b2[None, :]

    y_ptrs = Y + offs_m[:, None] * NOUT + offs_p[None, :]
    tl.store(y_ptrs, acc2, mask=mask_m[:, None] & mask_p[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.empty(hidden_size, input_size, dtype=torch.float32)
        self.b1 = torch.empty(hidden_size, dtype=torch.float32)
        self.w2 = torch.empty(num_classes, hidden_size, dtype=torch.float32)
        self.b2 = torch.empty(num_classes, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x):
        dev = x.device
        w1 = self.w1.to(dev)
        b1 = self.b1.to(dev)
        w2 = self.w2.to(dev)
        b2 = self.b2.to(dev)

        x = x.contiguous()
        M = x.shape[0]
        NIN = self.input_size
        NHID = self.hidden_size
        NOUT = self.num_classes

        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(NHID, BN))
        y = torch.empty((M, NOUT), dtype=torch.float32, device=dev)
        _act_kernel[grid](x, w1, b1, w2, b2, y,
                          M, NHID, NOUT, BM=BM, BN=BN,
                          NIN=NIN, NHID=NHID, NOUT=NOUT)
        return y
