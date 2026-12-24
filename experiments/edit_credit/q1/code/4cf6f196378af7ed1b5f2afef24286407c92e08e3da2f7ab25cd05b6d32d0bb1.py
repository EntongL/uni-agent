import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, K1,
                   N1: tl.constexpr, N2: tl.constexpr,
                   BM: tl.constexpr, BK1: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rn1 = tl.arange(0, N1)

    # ---- fc1 (X @ W1^T + b1) + ReLU : acc1 (BM, N1) ----
    acc1 = tl.zeros((BM, N1), dtype=tl.float32)
    for k in range(0, K1, BK1):
        rk = k + tl.arange(0, BK1)
        a = tl.load(x_ptr + rm[:, None] * K1 + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < K1), other=0.0)
        b = tl.load(w1_ptr + rn1[None, :] * K1 + rk[:, None],
                    mask=(rk[:, None] < K1), other=0.0)
        acc1 = tl.dot(a, b, acc1)
    bias1 = tl.load(b1_ptr + rn1).to(tl.float32)
    acc1 = acc1 + bias1[None, :]
    acc1 = tl.maximum(acc1, 0.0)  # ReLU

    # ---- Softmax(dim=1) + Hardtanh(-1,1) over the N1 feature axis ----
    row_max = tl.max(acc1, axis=1)
    e = tl.exp(acc1 - row_max[:, None])
    s = tl.sum(e, axis=1)
    p = e / s[:, None]
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    # ---- fc2 (p @ W2^T + b2) : per-class tl.sum reduction over N1 ----
    # N2 (num_classes) is tiny. Reducing each class explicitly keeps only the
    # (BM, N1) intermediate `p` in local memory (no 3-D (BM, N1, N2) tensor),
    # which avoids the NPU uniform-buffer (UB) overflow of a 3-D broadcast.
    for j in range(0, N2):
        wrow = tl.load(w2_ptr + j * N1 + rn1).to(tl.float32)  # (N1,)
        bj = tl.load(b2_ptr + j).to(tl.float32)               # scalar
        acc2 = tl.sum(p * wrow[None, :], axis=1) + bj          # (BM,)
        tl.store(out_ptr + rm * N2 + j, acc2, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.num_classes
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM = 16
        _fused_forward[(triton.cdiv(M, BM),)](
            x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, out,
            M, K1, N1, N2,
            BM=BM, BK1=64)
        return out
