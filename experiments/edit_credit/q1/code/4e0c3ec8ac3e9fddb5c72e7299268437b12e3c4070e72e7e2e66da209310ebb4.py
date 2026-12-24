import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_selu_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]

    # SELU
    alpha: tl.constexpr = 1.6732632423543772
    scale: tl.constexpr = 1.0507009873554805
    selu = tl.where(y > 0, y, alpha * tl.exp(y) - alpha)
    selu = scale * selu

    # GELU (tanh approximation)
    c: tl.constexpr = 0.7978845608028654
    gelu = 0.5 * selu * (1.0 + tl.math.tanh(c * (selu + 0.044715 * selu * selu * selu)))

    out = gelu.to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        torch.manual_seed(0)
        self._w = torch.randn(in_features, in_features, dtype=torch.float32) * (1.0 / in_features ** 0.5)
        self._b = torch.zeros(in_features, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, K = x.shape
        N = self.in_features
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_selu_gelu_kernel[grid](
            x, self._w, self._b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
