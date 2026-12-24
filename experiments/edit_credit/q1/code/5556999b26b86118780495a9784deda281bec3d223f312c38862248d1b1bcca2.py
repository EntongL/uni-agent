import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear(X, W, B, OUT, M, N, K,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[b, n] = sum_k hardswish(tanh(X[b,k])) * W[n,k] + B[n]
    # Single fused kernel: activation is computed elementwise inside the
    # K-loop and the Linear matmul is accumulated in fp32 (no tl.dot).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]   # [BM, BK]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # [BK, BN]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        xk = tl.load(x_ptrs)                 # [BM, BK] fp32
        t = tl.math.tanh(xk)
        hs = t * tl.clamp(t + 3.0, 0.0, 6.0) / 6.0
        wk = tl.load(w_ptrs)                 # [BK, BN] fp32
        acc += tl.sum(hs[:, :, None] * wk[None, :, :], axis=1)  # [BM, BN]
        x_ptrs += BK
        w_ptrs += BK

    bcol = tl.load(B + offs_n)               # [BN] fp32
    acc += bcol[None, :]
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # A genuine nn.Linear gives the same kaiming-uniform / uniform-bias
        # initialization and device RNG path as the reference; forward reads
        # back these exact stored parameters (no re-initialization).
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        dev = x.device
        orig_dtype = x.dtype
        x = x.contiguous().float()
        B, M = x.shape
        N = self.in_features
        K = M

        w = self.linear.weight.detach().float().contiguous()   # [N, K]
        b = self.linear.bias.detach().float().contiguous()     # [N]

        out = torch.empty((B, N), dtype=torch.float32, device=dev)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _fused_tanh_hardswish_linear[grid](x, w, b, out, B, N, K,
                                           BM=BM, BN=BN, BK=BK)
        return out.to(orig_dtype)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [128]
