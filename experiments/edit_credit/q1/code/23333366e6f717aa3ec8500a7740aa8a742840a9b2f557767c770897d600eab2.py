import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_kernel(x, out, N_ELEMENTS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMENTS
    x_val = tl.load(x + offs, mask=mask, other=0.0)
    # tanh
    exp_pos = tl.exp(2.0 * x_val)
    t = (exp_pos - 1.0) / (exp_pos + 1.0)
    # hardswish: x * relu6(x + 3) / 6
    h = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0
    tl.store(out + offs, h, mask=mask)


@triton.jit
def _matmul_kernel(activated, weight, bias, out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)

    # accumulated result
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        # load activated (BM, BK)
        a_tile = tl.load(activated + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        # load weight tile (BK, BN) from weight (N, K)
        w_tile = tl.load(weight + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(a_tile, w_tile)

    # add bias
    bias_val = tl.load(bias + offs_n)
    acc += bias_val[None, :]

    tl.store(out + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features

        # Step 1: compute tanh + hardswish
        activated = torch.empty((M, K), device=x.device, dtype=x.dtype)
        total_elements = M * K
        BLOCK_E = 1024
        grid_e = ((total_elements + BLOCK_E - 1) // BLOCK_E,)
        _tanh_hardswish_kernel[grid_e](x, activated, total_elements, BLOCK=BLOCK_E)

        # Step 2: matmul with bias
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 128
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _matmul_kernel[grid](activated, self.linear.weight, self.linear.bias, out,
                            M, N, K, BM=BM, BN=BN, BK=BK)
        return out
