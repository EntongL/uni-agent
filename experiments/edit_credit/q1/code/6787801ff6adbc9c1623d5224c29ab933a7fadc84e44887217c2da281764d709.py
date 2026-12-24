import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                                        M, N, K,
                                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    offs_n = pid_n * BN + tl.arange(0, BN)

    result = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k_off in range(0, K, BK):
        offs_k = k_off + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # tanh
        t = tl.math.tanh(x_tile)
        # hardswish: x * relu6(x + 3) / 6
        h = t * tl.minimum(tl.maximum(t + 3, 0), 6) / 6
        # W is (N, K) in PyTorch nn.Linear, so W[n, k]
        # We need W^T for dot: (BK, BN)
        w_tile = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                         mask=mask_k[:, None], other=0.0)
        result = tl.dot(h, w_tile, result)

    # add bias
    bias = tl.load(bias_ptr + offs_n)
    result += bias[None, :]

    # store
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 32
        grid = ((M // BM) * (N // BN),)

        _fused_tanh_hardswish_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
