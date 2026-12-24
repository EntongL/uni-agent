import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Elementwise ReLU: R = max(0, X). Used to reproduce the reference relu(h1)
# exactly (relu is exact / no rounding, so this matches F.relu bit-for-bit).
@triton.jit
def _relu_kernel(Xp, Rp, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(Xp + offs, mask=mask)
    r = tl.maximum(v, 0.0)
    tl.store(Rp + offs, r, mask=mask)


# Two-pass per-row boolean kernel on the raw second Linear output H2:
#   relu(H2) > 0  ==  H2 > 0
#   out[m,n] = (H2[m,n] > 0) AND (any_over_n H2[m,n] > 0)
@triton.jit
def _any_and_kernel(H2p, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    any_row = tl.zeros((BM,), dtype=tl.int8)
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(H2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        pos = (v > 0.0).to(tl.int8)
        any_row = tl.maximum(any_row, tl.max(pos, 1))

    any_row_b = any_row[:, None]
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(H2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        pos = (v > 0.0).to(tl.int8)
        outv = pos & any_row_b
        tl.store(Op + offs_m[:, None] * N + offs_n[None, :], outv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        # First Linear (matches reference addmm bit-for-bit).
        h1 = F.linear(x, self.fc1.weight, self.fc1.bias)

        # ReLU in Triton (exact op, no rounding difference vs F.relu).
        r1 = torch.empty_like(h1)
        total1 = M * N1
        RBLOCK = 1024
        _relu_kernel[(triton.cdiv(total1, RBLOCK),)](h1, r1, total1, BLOCK=RBLOCK)

        # Second Linear on the re-activated tensor.
        h2 = F.linear(r1, self.fc2.weight, self.fc2.bias)

        # relu(h2) > 0 == h2 > 0 ; fuse row-any and logical_and in Triton.
        out = torch.empty((M, N2), device=x.device, dtype=torch.int8)
        BM = 16
        grid = (triton.cdiv(M, BM),)
        _any_and_kernel[grid](h2, out, M, N2, BM=BM, BN=16, num_warps=4)

        return out.bool()
