import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hs_kernel(X, U, n_elem, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    t = tl.math.tanh(x)
    # hardswish: x * relu6(x+3) / 6
    hs = t * tl.minimum(tl.maximum(t + 3.0, 0.0), 6.0) / 6.0
    tl.store(U + offs, hs, mask=mask)


@triton.jit
def _gemm_kernel(A, W, B, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kmask = offs_k < K
        a_ptrs = A + offs_m[:, None] * K + (k + offs_k)[None, :]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        # W is (N, K); C[m,n] = sum_k A[m,k] * W[n,k]
        w_ptrs = W + offs_n[None, :] * K + (k + offs_k)[:, None]
        w = tl.load(w_ptrs, mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc += tl.dot(a, w)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        N = self.in_features
        M = x.numel() // N
        dev = x.device
        dt = x.dtype

        # fused tanh + hardswish elementwise
        u = torch.empty_like(x)
        BLOCK = 1024
        n_prog = triton.cdiv(M, BLOCK)
        _tanh_hs_kernel[(n_prog,)](x, u, M, BLOCK_SIZE=BLOCK)

        # GEMM: out = u @ W^T + b
        W = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M, N), device=dev, dtype=dt)
        BM = min(triton.next_power_of_2(M), 64)
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](u, W, b, out, M, N, N, BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    N = 128
    ref = Model(N).eval()
    cand = ModelNew(N)
    with torch.no_grad():
        cand.linear.weight.copy_(ref.linear.weight)
        cand.linear.bias.copy_(ref.linear.bias)
    x = torch.randn(64, 128)
    y_ref = ref(x)
    y_new = cand(x)
    print("max abs diff:", (y_ref - y_new).abs().max().item())
