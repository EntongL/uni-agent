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

    # rows for this block
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    # compute tanh(hardswish(x)) for the M x K tile of x rows
    # We need the full K dimension for the dot product
    # Load x tile, apply tanh then hardswish
    # x is (M, K), we process in K chunks
    a = tl.zeros((BM, BK), dtype=x_ptr.dtype.element_ty)
    for k_off in range(0, K, BK):
        offs_k = k_off + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # tanh
        t = tl.math.tanh(x_tile)
        # hardswish: x * relu6(x + 3) / 6, but here applied to t
        h = t * tl.minimum(tl.maximum(t + 3, 0), 6) / 6
        a = h

    # Now compute dot with W (K, N) slice
    offs_n = pid_n * BN + tl.arange(0, BN)
    # Load W tile (BK, BN) and compute
    # We need to redo the loop for the dot product
    result = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k_off in range(0, K, BK):
        offs_k = k_off + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        t = tl.math.tanh(x_tile)
        h = t * tl.minimum(tl.maximum(t + 3, 0), 6) / 6
        w_tile = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                         mask=mask_k[:, None], other=0.0)
        result += tl.dot(h, w_tile)

    # add bias
    bias = tl.load(bias_ptr + offs_n)
    result += bias[None, :]

    # store
    out_mask = mask_m[:, None]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        # Create parameters matching nn.Linear
        self.weight = nn.Parameter(torch.randn(in_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)

        _fused_tanh_hardswish_linear_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
