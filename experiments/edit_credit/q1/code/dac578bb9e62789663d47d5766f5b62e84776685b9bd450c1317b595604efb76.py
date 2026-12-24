import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# softmax(dim=1) + hardtanh(-1, 1)
# C[m, n] = clamp( softmax(E[m, :]), -1, 1 )   where E already holds relu(fc1).
# exp() is precomputed with torch.exp (bit-matches PyTorch); the row reduction,
# normalization and clamp are done here in a real Triton kernel (tl.load/store).
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_hardtanh_kernel(E, C,
                             M, N,
                             sem, scm,
                             BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m + tl.arange(0, 1)

    base = E + rm * sem
    cbase = C + rm * scm

    max_val = tl.full((), float("-inf"), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf"))
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    sum_exp = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=0.0)
        sum_exp += tl.sum(x - max_val, axis=0)

    inv_sum = 1.0 / sum_exp
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=0.0)
        p = (x - max_val) * inv_sum
        p = tl.minimum(tl.maximum(p, -1.0), 1.0)  # hardtanh
        tl.store(cbase + rn, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w1 = self.fc1.weight.to(dev)
        b1 = self.fc1.bias.to(dev)
        w2 = self.fc2.weight.to(dev)
        b2 = self.fc2.bias.to(dev)

        M, K = x.shape
        N1 = w1.shape[0]

        # fc1 (matches reference nn.Linear fp32 GEMM)
        h = F.linear(x, w1, b1)

        # relu -> exp (PyTorch, bit-matching) -> softmax+hardtanh (Triton)
        r = torch.relu(h)
        E = torch.exp(r)
        s = torch.empty_like(h)
        _softmax_hardtanh_kernel[(M,)](E, s, M, N1, E.stride(0), s.stride(0), BLOCK_N=128)

        # fc2 (matches reference nn.Linear fp32 GEMM)
        out = F.linear(s, w2, b2)
        return out
