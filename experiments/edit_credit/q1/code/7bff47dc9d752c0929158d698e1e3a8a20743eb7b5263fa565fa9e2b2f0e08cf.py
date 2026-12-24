import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_kernel(
    x_ptr,        # (T,) float32, T = B*K
    out_ptr,      # (T,) float32
    T,
    BLOCK: tl.constexpr,
):
    # Elementwise: mask = logical_or(x > 0, x < 1) -> 0/1.
    # Large elementwise tensor: fixed grid of 256 programs, loop tiles.
    pid = tl.program_id(0)
    NP = tl.num_programs(0)
    stride = NP * BLOCK
    offs0 = pid * BLOCK
    base = offs0 + tl.arange(0, BLOCK)
    ntiles = (T - offs0 + BLOCK - 1) // BLOCK
    for it in range(0, ntiles):
        offs = base + it * stride
        m = offs < T
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        r = tl.where((x > 0.0) | (x < 1.0), 1.0, 0.0)
        tl.store(out_ptr + offs, r, mask=m)


@triton.jit
def _gemm_bias_kernel(
    A_ptr,        # (B, K) float32 masked input
    B_ptr,        # (N + Nbias, K) float32, [0:N]=linear.weight, [N:]=bias (as rows)
    C_ptr,        # (B, N + Nbias) float32
    B, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Single GEMM over a fused (N + Nbias) output:
    #   C[:, :N]     = A @ W^T          (linear, no bias)
    #   C[:, N : N+1]= A @ bias^T       (the extra bias parameter)
    # Both operands are read straight from global memory (A is the masked
    # input produced by _mask_kernel); the only same-kernel read-back is the
    # weight/bias rows, which are read-only parameters.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_ptr += rm[:, None] * K + rk[None, :]
    B_ptr += rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(A_ptr)
        b = tl.load(B_ptr)
        acc += tl.dot(a, tl.trans(b))
        A_ptr += BLOCK_K
        B_ptr += BLOCK_K
    C_ptr += rm[:, None] * (N + BLOCK_N) + rn[None, :]
    tl.store(C_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, K = x.shape
        N = self.out_features
        T = B * K
        dev = x.device

        x32 = x.contiguous().float()
        w = self.linear.weight.contiguous().float()          # (N, K)
        bpar = self.bias.contiguous().float()                # (Nbias,)
        Nbias = bpar.numel()

        mask = torch.empty((T,), device=dev, dtype=torch.float32)
        _mask_kernel[(256,)](x32, mask, T, BLOCK=1024)
        mask = mask.view(B, K)

        # Fused weight rows: linear weight then the bias parameter as a row.
        wcat = torch.cat([w, bpar.reshape(1, K)], dim=0).contiguous()   # (N+Nbias, K)

        # One GEMM writes the linear part and the bias column.
        BM, BN, BK = 16, 16, 32
        y = torch.empty((B, N + Nbias), device=dev, dtype=torch.float32)
        _gemm_bias_kernel[(triton.cdiv(B, BM), triton.cdiv(N + Nbias, BN))](
            mask, wcat, y, B, K, N,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return y[:, :N]
