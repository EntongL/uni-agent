import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


def _blk(dim, cap):
    b = triton.next_power_of_2(int(dim))
    if b < 16:
        b = 16
    if b > cap:
        b = cap
    return b


@triton.jit
def _fused_kernel(Xp, W1p, B1p, W2p, B2p, Outp, M, K, H,
                  BM: tl.constexpr, BN: tl.constexpr, BK1: tl.constexpr):
    # BN covers the whole hidden dim H (BN >= H, power of two).
    # K-loop masks track the GLOBAL contraction index so the last partial tile
    # never reads out-of-bounds (a static local offset would over-read OOB and
    # corrupt the GEMM).
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < H

    # ---- GEMM1: y1 = relu(x @ W1^T + b1); W1 row-major [H, K] ----
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    x_base = Xp + offs_m[:, None] * K
    w1_base = W1p + offs_n[:, None] * K
    for k0 in tl.range(0, K, BK1):
        rk = k0 + tl.arange(0, BK1)
        km = rk < K
        x = tl.load(x_base + rk[None, :], mask=mask_m[:, None] & km[None, :], other=0.0)
        w1 = tl.load(w1_base + rk[None, :], mask=mask_n[:, None] & km[None, :], other=0.0)
        acc1 += tl.dot(x, tl.trans(w1))
    b1 = tl.load(B1p + offs_n, mask=mask_n, other=0.0)
    r1 = tl.maximum(acc1 + b1[None, :], 0.0)
    # zero out columns beyond H so they do not leak into GEMM2
    r1 = tl.where(mask_n[None, :], r1, 0.0)

    # ---- GEMM2: x2 = relu(r1 @ W2^T + b2); W2 row-major [H, H] ----
    # Single padded dot contracting over BN (== pow2(H)); r1 cols>=H and the
    # W2 in-dim cols>=H are zero, so padding terms vanish.
    offs_k2 = tl.arange(0, BN)
    w2_ptrs = W2p + offs_n[:, None] * H + offs_k2[None, :]
    w2 = tl.load(w2_ptrs, mask=mask_n[:, None] & (offs_k2[None, :] < H), other=0.0)
    acc2 = tl.dot(r1, tl.trans(w2))
    b2 = tl.load(B2p + offs_n, mask=mask_n, other=0.0)
    x2 = tl.maximum(acc2 + b2[None, :], 0.0)

    # ---- finalize: out[i,j] = (any_k x2[i,k]>0) AND (x2[i,j]>0) ----
    pos = (x2 > 0) & mask_n[None, :]
    row_any = tl.max(pos.to(tl.int32), axis=1)  # [BM]
    res = (pos & (row_any[:, None] > 0)).to(Outp.dtype.element_ty)
    o_ptrs = Outp + offs_m[:, None] * H + offs_n[None, :]
    tl.store(o_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        M, K = x.shape
        H = self.hidden_size
        dev = x.device

        w1 = self.fc1.weight.detach().to(torch.float32)
        b1 = self.fc1.bias.detach().to(torch.float32)
        w2 = self.fc2.weight.detach().to(torch.float32)
        b2 = self.fc2.bias.detach().to(torch.float32)

        BM = _blk(M, 64)
        BN = _blk(H, 64)          # covers full hidden dim
        BK1 = _blk(K, 64)

        out = torch.empty(M, H, dtype=torch.bool, device=dev)
        _fused_kernel[(triton.cdiv(M, BM),)](
            x, w1, b1, w2, b2, out, M, K, H,
            BM=BM, BN=BN, BK1=BK1)
        return out
