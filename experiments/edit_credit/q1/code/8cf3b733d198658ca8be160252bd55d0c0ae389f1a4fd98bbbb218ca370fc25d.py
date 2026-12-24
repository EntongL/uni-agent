import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Two-pass per-row boolean kernel:
#   out[m,n] = (X2[m,n] > 0) AND (any_over_n X2[m,n] > 0)
# X2 is the second relu output (all >= 0), so any(X2) == any(X2 > 0).
@triton.jit
def _any_and_kernel(X2p, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    any_row = tl.zeros((BM,), dtype=tl.int8)
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(X2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        pos = (v > 0.0).to(tl.int8)
        any_row = tl.maximum(any_row, tl.max(pos, 1))

    any_row_b = any_row[:, None]
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(X2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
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
        M = x.shape[0]
        N2 = self.fc2.out_features

        # Replicate the reference Linear+ReLU stack exactly (bit-identical values).
        h1 = F.relu(F.linear(x, self.fc1.weight, self.fc1.bias))
        h2 = F.relu(F.linear(h1, self.fc2.weight, self.fc2.bias))

        out = torch.empty((M, N2), device=x.device, dtype=torch.int8)
        BM = min(32, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, BM),)
        _any_and_kernel[grid](h2, out, M, N2, BM=BM, BN=16, num_warps=4)

        return out.bool()
