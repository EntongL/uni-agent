import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, w_ptr, b_ptr, mbias_ptr, out_ptr,
                      in_features, out_features,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < 128

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, in_features, 64):
        offs_k = k0 + tl.arange(0, 64)
        x_tile = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * in_features + offs_k[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    lin_bias = tl.load(b_ptr + offs_n)
    result = acc + lin_bias[None, :]
    model_bias = tl.load(mbias_ptr + offs_n)
    res = tl.less(result, model_bias[None, :])
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :],
             res, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        result = torch.empty((128, self.out_features), device=x.device, dtype=torch.bool)
        BM, BN = 128, 128
        grid = (128 // BM) * (self.out_features // BN)
        _linear_lt_kernel[(grid,)](
            x, self.linear.weight, self.linear.bias, self.bias, result,
            self.in_features, self.out_features, BM=BM, BN=BN)
        return result
