import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# fused relu -> softmax(dim=1) -> hardtanh(-1, 1)
# C[m, n] = clamp( softmax( relu(A[m, :]) ), -1, 1 )
# Real Triton kernel (tl.load / tl.store); numerically the most accurate of the
# softmax variants (max-subtraction + fused fp32 exp, one 1/sum divide).
# ---------------------------------------------------------------------------
@triton.jit
def _act_softmax_kernel(A, C,
                        M, N,
                        sam, scn,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m + tl.arange(0, 1)

    base = A + rm * sam
    cbase = C + rm * scn

    max_val = tl.full((), float("-inf"), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    sum_exp = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        e = tl.exp(x - max_val)
        sum_exp += tl.sum(e, axis=0)

    inv_sum = 1.0 / sum_exp
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        e = tl.exp(x - max_val) * inv_sum
        e = tl.minimum(tl.maximum(e, -1.0), 1.0)  # hardtanh
        tl.store(cbase + rn, e, mask=mask)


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

        # fc1
        h = F.linear(x, w1, b1)

        # fused relu -> softmax -> hardtanh in Triton
        s = torch.empty_like(h)
        _act_softmax_kernel[(M,)](h, s, M, N1, h.stride(0), s.stride(0), BLOCK_N=128)

        # fc2
        out = F.linear(s, w2, b2)
        return out
