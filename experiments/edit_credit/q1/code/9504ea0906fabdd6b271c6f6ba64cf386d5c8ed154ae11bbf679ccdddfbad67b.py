import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, lin_bias_ptr, add_bias_ptr, out_ptr,
    BATCH, IN_F, OUT_F,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [BATCH, IN_F]
    # w: [OUT_F, IN_F]  -> out[i,j] = sum_k x[i,k]*w[j,k]
    # output: [BATCH, OUT_F]
    pid = tl.program_id(0)
    num_n = OUT_F // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_idx = pid_m * BM + tl.arange(0, BM)
    n_idx = pid_n * BN + tl.arange(0, BN)

    x_ptrs = x_ptr + m_idx[:, None] * IN_F + tl.arange(0, BK)[None, :]
    w_ptrs = w_ptr + n_idx[None, :] * IN_F + tl.arange(0, BK)[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, IN_F, BK):
        xk = tl.load(x_ptrs)
        wk = tl.load(w_ptrs)
        acc += xk @ wk
        x_ptrs += BK
        w_ptrs += BK

    lin_bias = tl.load(lin_bias_ptr + n_idx)
    y = acc + lin_bias[None, :]
    # GELU tanh approximation
    c = 0.7978845608028654
    a = 0.044715
    inner = c * (y + a * y * y * y)
    gelu = 0.5 * y * (1.0 + tl.math.tanh(inner))
    add_bias = tl.load(add_bias_ptr + n_idx)
    result = gelu + add_bias[None, :]
    out_ptrs = out_ptr + m_idx[:, None] * OUT_F + n_idx[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = torch.randn(bias_shape)

    def forward(self, x):
        out = torch.empty(x.shape[0], self.linear.out_features, device=x.device, dtype=x.dtype)
        BM = 64
        BN = 256
        BK = 32
        grid = ((x.shape[0] // BM) * (self.linear.out_features // BN),)
        _linear_gelu_add_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            x.shape[0], x.shape[1], self.linear.out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
