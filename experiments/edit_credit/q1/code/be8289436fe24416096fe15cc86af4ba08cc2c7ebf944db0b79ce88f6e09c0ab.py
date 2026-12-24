import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_act_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    m_mask = m_off < N

    x = tl.load(x_ptr + m_off[:, None] * N + n_off[None, :],
                mask=m_mask[:, None], other=0.0)
    # w is [N, N] row-major: out = x @ W^T, so W[k, n] = w_ptr[k*N + n]
    w = tl.load(w_ptr + n_off[None, :] * N + m_off[:, None])
    acc = tl.dot(x, w)
    bias = tl.load(b_ptr + n_off)
    y = acc + bias[None, :]
    # tanh then gelu
    t = tl.math.tanh(y)
    out = t * 0.5 * (1.0 + tl.math.erf(t * 0.7071067811865476))
    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.input_features
        BM = 32
        BN = 32
        grid = ((x.shape[0] // BM) * (N // BN),)
        _linear_act_kernel[grid](
            x, self.linear.weight, self.linear.bias, out, N,
            BM=BM, BN=BN,
        )
        return out
