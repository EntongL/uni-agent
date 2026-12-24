import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, w_ptr, w_bias_ptr, threshold_ptr, out_ptr,
                       in_features, out_features,
                       BLK_M: tl.constexpr, BLK_N: tl.constexpr, BLK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(out_features, BLK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BLK_M
    n_start = pid_n * BLK_N

    acc = tl.zeros((BLK_M, BLK_N), dtype=tl.float32)
    for k in range(0, in_features, BLK_K):
        x_tile = tl.load(x_ptr + (m_start + tl.arange(0, BLK_M)) * in_features + k + tl.arange(0, BLK_K))
        w_tile = tl.load(w_ptr + (n_start + tl.arange(0, BLK_N)) * in_features + k + tl.arange(0, BLK_K))
        acc += x_tile @ tl.trans(w_tile)

    w_bias_val = tl.load(w_bias_ptr + n_start + tl.arange(0, BLK_N))
    result = acc + w_bias_val[None, :]

    thresh = tl.load(threshold_ptr + n_start + tl.arange(0, BLK_N))
    out_val = result < thresh[None, :]

    tl.store(out_ptr + (m_start + tl.arange(0, BLK_M)) * out_features + (n_start + tl.arange(0, BLK_N)), out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty(batch_size, self._out_features, dtype=torch.bool, device=x.device)
        BLK_M = 32
        BLK_N = 64
        BLK_K = 64
        grid = (triton.cdiv(batch_size, BLK_M) * triton.cdiv(self._out_features, BLK_N),)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self._in_features, self._out_features,
            BLK_M=BLK_M, BLK_N=BLK_N, BLK_K=BLK_K,
        )
        return out
