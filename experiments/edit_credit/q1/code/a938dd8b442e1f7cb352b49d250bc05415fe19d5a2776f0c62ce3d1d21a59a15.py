import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_mask_kernel(
    x_ptr,          # (T,) float32, T = B*K
    out_ptr,        # (T,) float32
    T,
    BLOCK: tl.constexpr,
):
    # Large elementwise tensor: mask = logical_or(x > 0, x < 1) -> 0/1.
    # Fixed grid of 256 programs; each loops its tile with tl.num_programs(0).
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
def _gemm_kernel(
    A_ptr,          # (B, K) float32 masked
    B_ptr,          # (N, K) float32 weight
    C_ptr,          # (B, N) float32
    bias_ptr,       # (N,) float32 linear bias
    B, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Standard GEMM: C = A @ B^T + bias   (A row-major BxK, B row-major NxK)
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
    acc += tl.load(bias_ptr + rn)[None, :]
    C_ptr += rm[:, None] * N + rn[None, :]
    tl.store(C_ptr, acc)


@triton.jit
def _add_bias_kernel(
    y_ptr,        # (B, N) float32
    bias_ptr,     # (N,) float32
    out_ptr,      # (B, N) float32
    N,
    BIAS_N,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    n0 = tl.program_id(1)
    n = n0 + tl.arange(0, BN)
    y = tl.load(y_ptr + b * N + n)
    bb = tl.load(bias_ptr + (n % BIAS_N))
    tl.store(out_ptr + b * N + n, y + bb)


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
        x32 = x.contiguous().float()
        w = self.linear.weight.contiguous().float()
        wb = self.linear.bias.contiguous().float()
        bpar = self.bias.contiguous().float()

        # 1) elementwise logical_or mask over the large (B*K) tensor
        mask = torch.empty((T,), device=x.device, dtype=torch.float32)
        _logical_or_mask_kernel[(256,)](x32, mask, T, BLOCK=1024)
        mask = mask.view(B, K)

        # 2) Linear: y = mask @ W^T + bias
        y = torch.empty((B, N), device=x.device, dtype=torch.float32)
        _gemm_kernel[(triton.cdiv(B, 16), triton.cdiv(N, 32))](
            mask, w, y, wb, B, K, N, BLOCK_M=16, BLOCK_N=32, BLOCK_K=64)

        # 3) add the extra bias parameter
        Nbias = bpar.numel()
        BN = min(triton.next_power_of_2(Nbias), 1024)
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        _add_bias_kernel[(B, triton.cdiv(N, BN))](y, bpar, out, N, Nbias, BN=BN)
        return out
