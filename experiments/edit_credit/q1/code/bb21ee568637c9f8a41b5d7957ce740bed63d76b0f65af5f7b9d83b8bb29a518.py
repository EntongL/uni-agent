import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # tanh
    t = tl.math.tanh(x)
    # hardswish: v * relu6(v + 3) / 6
    h = t * tl.maximum(tl.minimum(t + 3, 6), 0) / 6
    tl.store(out_ptr + offs, h, mask=mask)


@triton.jit
def _linear_kernel(activated_ptr, weight_ptr, bias_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    rows = pid_m * BM + tl.arange(0, BM)
    row_mask = rows < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    cols_n = pid_n * BN + tl.arange(0, BN)

    for k_start in range(0, K, BK):
        cols_k = k_start + tl.arange(0, BK)
        a_tile = tl.load(activated_ptr + rows[:, None] * K + cols_k[None, :],
                         mask=row_mask[:, None], other=0.0)
        # weight is [N, K] for nn.Linear, we need weight.T for matmul
        w_tile = tl.load(weight_ptr + cols_n[:, None] * K + cols_k[None, :],
                         mask=(cols_n < N)[:, None], other=0.0)
        acc += tl.dot(a_tile, tl.trans(w_tile))

    bias = tl.load(bias_ptr + cols_n, mask=cols_n < N, other=0.0)
    acc += bias[None, :]

    tl.store(out_ptr + rows[:, None] * N + cols_n[None, :], acc,
             mask=row_mask[:, None] & (cols_n < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.in_features
        K = self.in_features
        total_elements = M * K

        # Step 1: apply tanh + hardswish elementwise
        activated = torch.empty((M, K), device=x.device, dtype=torch.float32)
        BLOCK_EW = 1024
        grid_ew = ((total_elements + BLOCK_EW - 1) // BLOCK_EW,)
        _tanh_hardswish_kernel[grid_ew](x, activated, total_elements, BLOCK=BLOCK_EW)

        # Step 2: linear layer
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM = 64
        BN = 64
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_kernel[grid](
            activated, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
