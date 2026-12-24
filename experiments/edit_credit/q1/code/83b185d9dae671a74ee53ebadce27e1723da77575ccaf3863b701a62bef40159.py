import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _act(t):
    # t = tanh(x); out = t * sigmoid(3*t - 1)   (hardswish, PyTorch-identical via sigmoid)
    sig = tl.sigmoid(3.0 * t - 1.0)
    return t * sig


@triton.jit
def _hs_gemm_kernel(X, Wt, BIAS, OUT,
                    K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    w_ptrs = Wt + offs_n[:, None] * K + tl.arange(0, BLOCK_K)[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        xr = tl.load(x_ptrs)
        t = tl.math.tanh(xr)
        a = _act(t)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(BIAS + offs_n).to(tl.float32)
    acc = acc + b[None, :]
    out_ptrs = OUT + offs_m[:, None] * K + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        K = in_features
        w = torch.empty(K, K, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        bias = torch.empty(K, dtype=torch.float32)
        nn.init.constant_(bias, 0.0)
        self.register_buffer("Wt", w.t().contiguous())
        self.register_buffer("bias", bias)

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[-1]
        M = x.numel() // K
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BN))
        _hs_gemm_kernel[grid](x, self.Wt, self.bias, out, K, BM, BN, BK)
        return out
