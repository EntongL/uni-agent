import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stage A: elementwise sigmoid. Fixed grid of 256 programs, loop tiles with
# tl.num_programs(0). Plain fp32 load/store (no dot) -> exact vs torch.
# ---------------------------------------------------------------------------
@triton.jit
def _sigmoid_kernel(X, S, total,
                    TILE: tl.constexpr, LOOP_STEPS: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    base = pid * TILE
    for i in tl.range(LOOP_STEPS):
        offs = base + i * (P * TILE) + tl.arange(0, TILE)
        x = tl.load(X + offs)
        tl.store(S + offs, tl.sigmoid(x))


# ---------------------------------------------------------------------------
# Stage B: fp32 GEMM + bias. out[m,n] = sum_k S[m,k] * W[n,k] + b[n].
# tl.dot in fp32 (no TF32 on CANN; fp32 dot is elementwise-accurate).
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_bias_kernel(S, W, B, Y,
                      M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M

    s_ptrs = S + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)
    for _ in range(0, K, BK):
        s = tl.load(s_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(s, tl.trans(w))
        s_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n)
    acc += b[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.linear.weight.shape[0]
        W = self.linear.weight.contiguous()
        b = self.bias.contiguous()
        total = M * K

        # Stage A
        sig = torch.empty((M, K), dtype=x2.dtype, device=dev)
        TILE = 256
        P = 256
        loop_steps = (total + (P * TILE) - 1) // (P * TILE)
        _sigmoid_kernel[(P,)](x2, sig, total, TILE=TILE, LOOP_STEPS=loop_steps)

        # Stage B
        y = torch.empty((M, N), dtype=x2.dtype, device=dev)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_bias_kernel[grid](sig, W, b, y, M, K, N, BM=BM, BN=BN, BK=BK)
        return y
