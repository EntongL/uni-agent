import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    A, W, B, Out,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W[n, k] -> b_ptrs[n, k]
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs).to(tl.float32)
        b = tl.load(b_ptrs).to(tl.float32)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    # add bias
    bias = tl.load(B + offs_n).to(tl.float32)
    acc += bias[None, :]

    # log_softmax over N (row-wise). Each program owns a full row tile of N only if
    # BN == N. We require BN == N so the whole row is in this program.
    x_max = tl.max(acc, 1)
    e = tl.exp(acc - x_max[:, None])
    lse = x_max + tl.log(tl.sum(e, 1))
    logsm = acc - lse[:, None]

    sig = tl.sigmoid(logsm)
    hs = sig * 0.2 + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)

    c_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, hs.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size

        w = self.fc1.weight
        b = self.fc1.bias

        Out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = N
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](x, w, b, Out, M, N, K, BM=BM, BN=BN, BK=BK)
        return Out
