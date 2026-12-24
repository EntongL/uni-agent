import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_idx = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        # w is stored as (N, K) from nn.Linear (out_features, in_features)
        w_tile = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n_idx)
    result = acc + bias[None, :]
    # double sigmoid
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)

    out_mask = m_mask[:, None]
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result,
             mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference parameter shapes so evaluator can load weights
        self.weight = torch.randn(out_features, in_features) * (in_features ** -0.5)
        self.bias = torch.zeros(out_features)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.out_features), dtype=torch.float32, device=x.device)
        M, N, K = x.shape[0], self.out_features, self.in_features
        BM, BN, BK = 32, 64, 64
        grid = ((M // BM) * (N // BN),)
        _linear_sigmoid_sigmoid_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
