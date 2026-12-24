import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_tril_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # x: (M, K), w: (N, K), bias: (N,), out: (M, N)
    # out = gelu(x @ w.T + bias); then tril (row >= col)
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)

    m_mask = m_idx < M
    n_mask = n_idx < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_idx = k + tl.arange(0, BK)
        x_val = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :], mask=m_mask[:, None], other=0.)
        w_val = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :], mask=n_mask[:, None], other=0.)
        acc += tl.dot(x_val, tl.trans(w_val))

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + n_idx, mask=n_mask, other=0.)
        acc += bias_val[None, :]

    # GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    t = c * (acc + 0.044715 * acc * acc * acc)
    gelu = 0.5 * acc * (1 + tl.math.tanh(t))

    # tril: keep where row >= col
    row_idx = m_idx
    col_idx = n_idx
    tril_mask = row_idx[:, None] >= col_idx[None, :]
    result = tl.where(tril_mask, gelu, 0.)

    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.gelu = nn.GELU()
        self._in_features = in_features
        self._out_features = out_features
        self._bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = self._out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        BK = 32
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _linear_gelu_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias if self._bias else x, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            HAS_BIAS=self._bias,
        )
        return out
