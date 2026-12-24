import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_sigmoid_sigmoid(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    K,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused out[m, n] = sigmoid(sigmoid(x[m, :] @ W[n, :].T + b[n])).

    x: [M, K] row-major, W: [N, K] row-major (nn.Linear weight), b: [N].
    Each program computes one BLOCK_M x BLOCK_N tile of the GEMM, accumulating
    in fp32, then applies two sigmoids and stores in fp32. Partial K tiles are
    masked so out-of-range contributions are zero and tl.dot stays safe.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        b = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None], other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
        offs_k += BLOCK_K

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    z = acc + bias[None, :]

    s1 = 1.0 / (1.0 + tl.exp(-z))
    s2 = 1.0 / (1.0 + tl.exp(-s1))

    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        s2,
        mask=mask_m[:, None] & mask_n[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_sigmoid_sigmoid[grid](
            x, w, b, out, M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
