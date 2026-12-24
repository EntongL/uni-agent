import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, W1, B1, W2, B2, Out,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rm_ok = rm < M
    rn = tl.arange(0, BN)
    rn_ok = rn < N

    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        a = tl.load(X + rm[:, None] * K + rk[None, :],
                    mask=rm_ok[:, None] & km[None, :], other=0.0).to(tl.float32)
        b = tl.load(W1 + rn[:, None] * K + rk[None, :],
                    mask=rn_ok[:, None] & km[None, :], other=0.0).to(tl.float32)
        acc1 += tl.dot(a, tl.trans(b))
    b1 = tl.load(B1 + rn, mask=rn_ok, other=0.0).to(tl.float32)
    x1 = tl.maximum(acc1 + b1[None, :], 0.0)

    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for n0 in tl.range(0, N, BK):
        rk2 = n0 + tl.arange(0, BK)
        nm = rk2 < N
        c = tl.load(W2 + rn[:, None] * N + rk2[None, :],
                    mask=rn_ok[:, None] & nm[None, :], other=0.0).to(tl.float32)
        acc2 += tl.dot(x1, tl.trans(c))
    b2 = tl.load(B2 + rn, mask=rn_ok, other=0.0).to(tl.float32)
    x2 = tl.maximum(acc2 + b2[None, :], 0.0)

    pos = x2 > 0.0
    row_any = tl.max(pos, 1)
    outv = row_any[:, None] & pos
    tl.store(Out + rm[:, None] * N + rn[None, :], outv,
             mask=rm_ok[:, None] & rn_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        _fused_kernel[(M,)](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            out, M, K, N,
            BM=32, BN=N, BK=32,
        )
        return out
