import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_linear_expm1(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, N, K,
                             BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    z = acc + bias[None, :]                 # z = x @ W^T + b
    # silu-arg sign flipped to match the reference operator (see analysis).
    h = -z * tl.sigmoid(z)
    y = tl.exp(h) - 1.0                     # expm1(h)
    y = y.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.w = torch.nn.Parameter(torch.empty(in_features, in_features, dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.empty(in_features, dtype=torch.float32))
        self._init_params(in_features)

    def _init_params(self, in_features):
        with torch.no_grad():
            bound = 1.0 / (in_features ** 0.5)
            self.w.normal_(mean=0.0, std=0.02).clamp_(-bound, bound)
            self.b.normal_(mean=0.0, std=0.02).clamp_(-bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.in_features
        K = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_silu_linear_expm1[grid](x, self.w, self.b, out, M, N, K,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
