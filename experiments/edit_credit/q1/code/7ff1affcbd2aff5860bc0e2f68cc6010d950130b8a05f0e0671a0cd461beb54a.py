import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_act_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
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
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    for _ in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # ELU: x if x > 0 else expm1(x)
    acc = tl.where(acc > 0, acc, tl.exp(acc) - 1.0)
    # Hardshrink with lambda=0.5
    acc = tl.where((acc > 0.5) | (acc < -0.5), acc, 0.0)

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match nn.Linear weight layout: [out_features, in_features], bias [out_features]
        torch.manual_seed(0)
        nn_init_scale = (1.0 / in_features) ** 0.5
        self._w = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float32)
        )
        self._b = nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self._w, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self._b, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = 16 if M < 16 else 32
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_act_kernel[grid](
            x, self._w, self._b, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    inp = torch.randn(16, 2048)
    m = ModelNew(2048, 1024)
    out = m(inp)
    print(out.shape, out.dtype)
