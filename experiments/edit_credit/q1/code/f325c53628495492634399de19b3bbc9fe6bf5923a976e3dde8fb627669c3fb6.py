import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, C,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptrs = X + offs_m[:, None] * K + (k + offs_k)[None, :]
        a = tl.load(a_ptrs)
        t = tl.math.tanh(a)
        # hardswish: t * relu6(t+3) / 6
        a = t * tl.minimum(tl.maximum(t + 3.0, 0.0), 6.0) / 6.0
        w_ptrs = W + offs_n[None, :] * K + (k + offs_k)[:, None]
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.register_buffer("weight",
                             torch.empty(in_features, in_features, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(in_features, dtype=torch.float32))

    def forward(self, x):
        N = self.in_features
        M = x.numel() // N
        dt = x.dtype
        out = torch.empty((M, N), device=x.device, dtype=dt)
        BM = triton.next_power_of_2(M)
        BN = 32
        BK = 32
        grid = (M // BM, N // BN)
        _fused_kernel[grid](x, self.weight, self.bias, out,
                            M=M, N=N, K=N, BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    N = 128
    ref = Model(N).eval()
    cand = ModelNew(N)
    with torch.no_grad():
        cand.weight.copy_(ref.linear.weight)
        cand.bias.copy_(ref.linear.bias)
    x = torch.randn(64, 128)
    y_ref = ref(x)
    y_new = cand(x)
    print("max abs diff:", (y_ref - y_new).abs().max().item())
