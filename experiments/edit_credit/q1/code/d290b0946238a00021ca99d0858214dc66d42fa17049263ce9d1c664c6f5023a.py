import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused single kernel (exactly ONE Triton launch for the whole operator):
#   1) prod[b, hw] = prod over k in [0,K) of x[b, k, hw]   (float32)
#   2) out = float32( int64_trunc(prod) ^ int64_trunc(other) )
# One program handles one row (pid_m) x a tile of the HW axis.  The dim-1
# reduction over the K channels is an in-kernel loop accumulating a product,
# so there is no scratch buffer and no second kernel launch.
# torch .type(torch.int64) on a float truncates toward zero (LLVM fptosi); the
# XOR must run at 64-bit width so negative sign-extension bits match torch.
@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, K, N,
                     BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = n < N

    base = x_ptr + pid_m * (K * N)
    acc = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
    for kk in range(0, K):
        val = tl.load(base + (kk * N + n), mask=nmask, other=0.0)
        acc = acc * val

    other = tl.load(other_ptr + n, mask=nmask, other=0.0)

    a64 = acc.to(tl.int64)
    b64 = other.to(tl.int64)
    x64 = a64 ^ b64
    out_f = x64.to(tl.float32)

    tl.store(out_ptr + pid_m * N + n, out_f, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        M, K, H, W = x.shape
        N = H * W
        out = torch.empty((M, 1, H, W), dtype=torch.float32, device=x.device)
        other = self.other.reshape(N)

        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))
        _prod_xor_kernel[grid](x, other, out, K, N, BLOCK_N=BLOCK_N)
        return out
