import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Kernel 1: per-row product over dim=1 (channels), stored as float32 ----
# prod[b, hw] = prod over k in [0,K) of x[b, k, hw]
# The product is written to a float32 scratch buffer (prod_scratch) rather than
# accumulated in float64, to keep scratch memory bounded (32MB not 128MB).
@triton.jit
def _prod_kernel(x_ptr, prod_ptr, K, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = n < N

    base = x_ptr + pid_m * (K * N)
    acc = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
    for kk in range(0, K):
        val = tl.load(base + (kk * N + n), mask=nmask, other=0.0)
        acc = acc * val

    tl.store(prod_ptr + pid_m * N + n, acc, mask=nmask)


# ---- Kernel 2: bitwise_xor(prod_int64, other_int64) -> float32 ----
# Reproduce torch exactly with value conversions (no bitcast):
#   int64_trunc(prod_f32) ^ int64_trunc(other_f32)  ->  float32
# torch .type(torch.int64) on a float truncates toward zero (LLVM fptosi).
# The XOR must run at 64-bit width so negative sign-extension bits match.
@triton.jit
def _xor_kernel(prod_ptr, other_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = n < N

    prod = tl.load(prod_ptr + pid_m * N + n, mask=nmask, other=0.0)
    other = tl.load(other_ptr + n, mask=nmask, other=0.0)

    a64 = prod.to(tl.int64)
    b64 = other.to(tl.int64)
    x64 = a64 ^ b64
    out_f = x64.to(tl.float32)

    tl.store(out_ptr + pid_m * N + n, out_f, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K, H, W = x.shape
        N = H * W
        device = x.device

        prod_scratch = torch.empty((M, N), dtype=torch.float32, device=device)
        out = torch.empty((M, 1, H, W), dtype=torch.float32, device=device)
        out_view = out.view(M, N)
        other = self.other.reshape(N)

        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))

        _prod_kernel[grid](x, prod_scratch, K, N, BLOCK_N=BLOCK_N)
        _xor_kernel[grid](prod_scratch, other, out_view, N, BLOCK_N=BLOCK_N)

        return out
