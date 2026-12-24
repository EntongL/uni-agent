import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(X, W, BIAS, OUT,
                            M, N, K,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_ok = offs_m < M
    n_ok = offs_n < N
    k_ok = offs_k < K

    # x: (M, K), weight: (N, K). Compute out[m, n] = sum_k x[m,k]*w[n,k]
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    x_tile = tl.load(x_ptrs, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
    w_tile = tl.load(w_ptrs, mask=n_ok[None, :] & k_ok[:, None], other=0.0)
    acc = tl.sum(x_tile[:, :, None] * w_tile[None, :, :], axis=1)

    bias = tl.load(BIAS + offs_n, mask=n_ok, other=0.0)
    acc = acc * bias[None, :]

    row_ok = offs_m[:, None] <= offs_n[None, :]
    valid = m_ok[:, None] & n_ok[None, :]
    acc = tl.where(row_ok & valid, acc, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(16, triton.next_power_of_2(M))
        BLOCK_N = min(64, triton.next_power_of_2(N))
        BLOCK_K = max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_matmul_mul_kernel[grid](x, self.weight, self.bias, out, M, N, K,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    in_features = 3
    out_features = 64
    bias_shape = (out_features,)
    batch_size = 16
    ref = Model(in_features, out_features, bias_shape)
    cand = ModelNew(in_features, out_features, bias_shape)
    cand.weight = ref.weight
    cand.bias = ref.bias
    x = torch.randn(batch_size, in_features)
    r = ref(x)
    c = cand(x)
    print("max err", (r - c).abs().max().item())
