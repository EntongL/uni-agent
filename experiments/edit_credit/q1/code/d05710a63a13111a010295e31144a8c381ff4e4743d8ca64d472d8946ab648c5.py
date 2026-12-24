import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_fc1_relu(x_ptr, w1_ptr, b1_ptr, h1_ptr,
                     M, K1,
                     H: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, H)

    acc1 = tl.zeros((BM, H), dtype=tl.float32)
    for k in range(0, K1, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K1 + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < K1), other=0.0)
        b = tl.load(w1_ptr + rh[None, :] * K1 + rk[:, None],
                    mask=(rk[:, None] < K1), other=0.0)
        acc1 = tl.dot(a, b, acc1)
    bias1 = tl.load(b1_ptr + rh).to(tl.float32)
    acc1 = acc1 + bias1[None, :]
    acc1 = tl.maximum(acc1, 0.0)  # ReLU
    tl.store(h1_ptr + rm[:, None] * H + rh[None, :], acc1, mask=mask_m[:, None])


@triton.jit
def _stage2_fc2_relu_any_and(h1_ptr, w2_ptr, b2_ptr, anyrow_ptr, out_ptr,
                             M,
                             H: tl.constexpr,
                             BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, H)

    # ---- fc2 (H1 @ W2^T + b2) + ReLU : acc2 (BM, H) ----
    acc2 = tl.zeros((BM, H), dtype=tl.float32)
    for k in range(0, H, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(h1_ptr + rm[:, None] * H + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < H), other=0.0)
        b = tl.load(w2_ptr + rh[None, :] * H + rk[:, None],
                    mask=(rk[:, None] < H), other=0.0)
        acc2 = tl.dot(a, b, acc2)
    bias2 = tl.load(b2_ptr + rh).to(tl.float32)
    acc2 = acc2 + bias2[None, :]
    acc2 = tl.maximum(acc2, 0.0)  # ReLU -> x

    # ---- x_any = any(x>0, dim=1) : row OR of (BM,) positives ----
    pos = acc2 > 0.0
    anyrow = tl.max(tl.where(pos, 1.0, 0.0), axis=1)  # (BM,)

    # ---- logical_and(x_any[:,None], x>0) : per-tile store (int8 0/1) ----
    andv = tl.where((anyrow[:, None] > 0.0) & (acc2 > 0.0), 1, 0)
    tl.store(out_ptr + rm[:, None] * H + rh[None, :], andv, mask=mask_m[:, None])
    tl.store(anyrow_ptr + rm, anyrow.to(tl.int8), mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        H = self.hidden_size
        dev = x.device

        h1 = torch.empty((M, H), device=dev, dtype=torch.float32)
        out8 = torch.empty((M, H), device=dev, dtype=torch.int8)
        anyrow = torch.empty((M,), device=dev, dtype=torch.int8)

        BM = 16
        BK = 32

        _stage1_fc1_relu[(triton.cdiv(M, BM),)](
            x, self.fc1.weight, self.fc1.bias, h1,
            M, K1, H, BM=BM, BK=BK)

        _stage2_fc2_relu_any_and[(triton.cdiv(M, BM),)](
            h1, self.fc2.weight, self.fc2.bias, anyrow, out8,
            M, H, BM=BM, BK=BK)

        return out8.to(torch.bool)
