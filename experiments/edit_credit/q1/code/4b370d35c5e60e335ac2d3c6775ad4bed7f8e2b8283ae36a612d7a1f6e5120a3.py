import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_kernel(x_ptr, w1t_ptr, b1_ptr, y_ptr,
                  M, K, H,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    wt_ptrs = w1t_ptr + offs_k[:, None] * H + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(wt_ptrs)
        acc = tl.dot(a, b)
        x_ptrs += BK
        wt_ptrs += BK * H
    bn = tl.load(b1_ptr + offs_n)
    acc = acc + bn[None, :]
    y = tl.maximum(acc, 0.0)
    y_ptrs = y_ptr + offs_m[:, None] * H + offs_n[None, :]
    tl.store(y_ptrs, y)


@triton.jit
def _gemm2_any_and_kernel(y_ptr, w2t_ptr, b2_ptr, anyrow_ptr, out_ptr,
                          M, H,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    y_ptrs = y_ptr + offs_m[:, None] * H + offs_k[None, :]
    wt_ptrs = w2t_ptr + offs_k[:, None] * H + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=y_ptr.dtype.element_ty)
    for _k in range(0, H, BK):
        a = tl.load(y_ptrs)
        b = tl.load(wt_ptrs)
        acc = tl.dot(a, b)
        y_ptrs += BK
        wt_ptrs += BK * H

    bn = tl.load(b2_ptr + offs_n)
    z = acc + bn[None, :]
    zrelu = tl.maximum(z, 0.0)

    pos_mask = (zrelu > 0.0)
    row_any = tl.max(tl.where(pos_mask, 1, 0), 1)
    anyrow_mask = (row_any > 0)

    result = anyrow_mask[:, None] & (z > 0.0)
    out_ptrs = out_ptr + offs_m[:, None] * H + offs_n[None, :]
    tl.store(out_ptrs, result)

    slot_row = tl.where((offs_n[None, :] == 0), row_any[:, None], tl.zeros((BM, 1), dtype=tl.int32))
    slot_val = tl.max(slot_row, 1)
    tl.atomic_or(anyrow_ptr + offs_m, slot_val)


def _cfg_gemm(M, N, K):
    if M < 16:
        BM = 16
    elif M < 64:
        BM = 32
    else:
        BM = 64
    if N < 16:
        BN = 16
    elif N < 64:
        BN = 32
    else:
        BN = 64
    if K < 32:
        BK = 16
    elif K < 64:
        BK = 32
    else:
        BK = 64
    return BM, BN, BK


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        M = x.shape[0]
        K = self.input_size
        H = self.hidden_size

        w1t = w1.t().contiguous()
        w2t = w2.t().contiguous()

        y = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M, H), dtype=torch.bool, device=x.device)
        anyrow = torch.zeros((M,), dtype=torch.int32, device=x.device)

        BM, BN, BK = _cfg_gemm(M, K, K)
        _gemm1_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, w1t, b1, y, M, K, H, BM=BM, BN=BN, BK=BK)

        BM2, BN2, BK2 = _cfg_gemm(M, H, H)
        _gemm2_any_and_kernel[(triton.cdiv(M, BM2),)](
            y, w2t, b2, anyrow, out, M, H, BM=BM2, BN=BN2, BK=BK2)

        return out
