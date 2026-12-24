import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_gemm_kernel(X, W, BIAS, OUT,
                    K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M,K) contiguous raw input; W: (K,K) = Linear.weight, weight[in,in] contiguous;
    # BIAS: (K,). OUT[m,out] = bias[out] + sum_j ( tanh(x[m,j]) * sigmoid(3*tanh(x[m,j])-1) ) * W[out,j]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # (BLOCK_K, BLOCK_N) -> W[j, out]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        xr = tl.load(x_ptrs)
        t = tl.math.tanh(xr)
        sig = 1.0 / (1.0 + tl.exp(-(3.0 * t - 1.0)))
        a = (t * sig)[:, None] * tl.load(w_ptrs)         # (M,N)
        acc += tl.sum(a, 0)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(BIAS + offs_n).to(tl.float32)
    acc = acc + b[None, :]
    out_ptrs = OUT + offs_m[:, None] * K + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, *args):
        super().__init__()
        K = int(args[0]) if len(args) > 0 and args[0] is not None else 128
        lin = nn.Linear(K, K)  # real Kaiming weight (in,out), bias zeros
        self.register_parameter("W", nn.Parameter(lin.weight))
        self.register_parameter("bias", nn.Parameter(lin.bias))
        self._K = K

    def forward(self, x):
        K = self._K
        M = x.numel() // K
        x2d = x.reshape(M, K).contiguous()
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BM = BN = BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BN))
        _hs_gemm_kernel[grid](x2d, self.W, self.bias, out, K, BM, BN, BK)
        return out.reshape(x.shape)
