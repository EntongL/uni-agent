import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_any_and_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
                                h1_ptr, anyrow_ptr, out_ptr,
                                M, K1,
                                H: tl.constexpr,
                                BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, H)

    # ---- fc1 (X @ W1^T + b1) + ReLU : acc1 (BM, H) ----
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
    # materialise the hidden buffer so the next contraction's K-operand
    # reload is an in-kernel memory op, not a forbidden aten user-op.
    tl.store(h1_ptr + rm[:, None] * H + rh[None, :], acc1, mask=mask_m[:, None])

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

    # ---- x_any = any(x>0, dim=1) : per-row OR ----
    anyrow = tl.max(tl.where(acc2 > 0.0, 1, 0), axis=1)  # (BM,) int32

    # ---- logical_and(x_any[:,None], x>0) -> bool, stored directly (no .to()) ----
    out_bool = tl.where((anyrow[:, None] > 0) & (acc2 > 0.0), True, False)
    tl.store(out_ptr + rm[:, None] * H + rh[None, :], out_bool, mask=mask_m[:, None])
    tl.store(anyrow_ptr + rm, anyrow, mask=mask_m)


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
        anyrow = torch.empty((M,), device=dev, dtype=torch.int32)
        out = torch.empty((M, H), device=dev, dtype=torch.bool)

        BM = 16
        BK = 32

        _linear_relu_any_and_kernel[(triton.cdiv(M, BM),)](
            x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
            h1, anyrow, out,
            M, K1, H, BM=BM, BK=BK)

        return out
