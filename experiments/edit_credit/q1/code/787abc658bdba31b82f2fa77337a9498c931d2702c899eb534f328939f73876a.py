import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_any_kernel(X, W1, B1, W2, B2, OUT,
                                  B, N, K,
                                  M: tl.constexpr):
    # One program per output row (b).  Fully fuses:
    #   x = relu(fc1(x)); x2 = relu(fc2(x)); any_row = x2.any(dim=1)
    #   out[b,n] = (x2[b,n] > 0) AND any_row[b]
    # fp32 accumulate mirrors cuBLAS bf16 Linear numerics; the final
    # boolean is a strict x2 > 0 sign test (no eps), matching torch.
    b = tl.program_id(0)

    rm = tl.arange(0, M)
    rk = tl.arange(0, M)

    # ---- fc1 + relu:  x[B,N] = relu( X[B,K] @ W1[N,K]^T + B1[N] ) ----
    acc1 = tl.zeros((M, M), dtype=tl.float32)
    for k0 in tl.range(0, K, M):
        km = k0 + rk
        a = tl.load(X + b * K + km, mask=km < K, other=0.0).to(tl.float32)
        w1 = tl.load(W1 + rm[:, None] * K + km[None, :],
                     mask=(km < K)[None, :], other=0.0).to(tl.float32)
        acc1 = tl.dot(a[None, :], w1, acc1)
    bias1 = tl.load(B1 + rm, mask=rm < N, other=0.0).to(tl.float32)
    x = tl.maximum(acc1 + bias1[None, :], 0.0)

    # ---- fc2 + relu:  x2[B,N] = relu( x @ W2[N,K]^T + B2[N] ) ----
    acc2 = tl.zeros((M, M), dtype=tl.float32)
    for k0 in tl.range(0, N, M):
        kn = k0 + rk
        xk = tl.sum(tl.where(rk[None, :] == kn[:, None], x, 0.0), axis=1)
        w2 = tl.load(W2 + rm[:, None] * N + kn[None, :],
                     mask=(kn < N)[None, :], other=0.0).to(tl.float32)
        acc2 = tl.dot(xk[None, :], w2, acc2)
    bias2 = tl.load(B2 + rm, mask=rm < N, other=0.0).to(tl.float32)
    x2 = tl.maximum(acc2 + bias2[None, :], 0.0)

    # ---- boolean logic (fp32, sign-identical to relu) ----
    anyrow = tl.sum((x2 > 0.0).to(tl.int32)) > 0
    res = (x2 > 0.0) & anyrow
    tl.store(OUT + b * N + rm, res, mask=rm < N)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        B = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        M = 16

        x32 = x.float().contiguous()
        W1 = self.fc1.weight.detach().float().contiguous()
        B1 = self.fc1.bias.detach().float().contiguous()
        W2 = self.fc2.weight.detach().float().contiguous()
        B2 = self.fc2.bias.detach().float().contiguous()
        out = torch.empty((B, N), device=x.device, dtype=torch.bool)

        _fused_linear_relu_any_kernel[(B,)](x32, W1, B1, W2, B2, out,
                                            B, N, K, M=M)
        return out
