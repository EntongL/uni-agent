import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, K, M,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    n_per_row = tl.cdiv(N, BLOCK_N)
    n_start = (pid // n_per_row) * BLOCK_N
    m_start = (pid % n_per_row) * BLOCK_M

    n_idx = n_start + tl.arange(0, BLOCK_N)
    m_idx = m_start + tl.arange(0, BLOCK_M)
    n_mask = n_idx < N
    m_mask = m_idx < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_idx < K
        a = tl.load(x_ptr + (n_idx[None, :] * K) + k_idx[:, None],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        b = tl.load(w_ptr + (k_idx[:, None] * M) + m_idx[None, :],
                    mask=k_mask[:, None] & m_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + m_idx, mask=m_mask, other=0.0)
        acc += bias[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    out_ptr + (n_idx[:, None] * M) + m_idx[None, :]
    tl.store(out_ptr + (n_idx[:, None] * M) + m_idx[None, :], out,
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.weight = torch.empty(out_features, in_features)
        self.bias = torch.empty(out_features) if bias else None
        self._flat_in = None

    def _init_params(self, device):
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / self.in_features) ** 0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)
        if self.has_bias:
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def npu(self, device, *args, **kwargs):
        self.weight = self.weight.to(device)
        if self.has_bias:
            self.bias = self.bias.to(device)
        self._init_params(device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        K = C * H * W
        M = self.out_features
        out = torch.empty(N, M, device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        BLOCK_K = 32
        BLOCK_M = 32
        n_per_row = (N + BLOCK_N - 1) // BLOCK_N
        m_tiles = (M + BLOCK_M - 1) // BLOCK_M
        grid = (n_per_row * m_tiles,)

        _flatten_linear_kernel[grid](
            x, self.weight, self.bias, out,
            N, K, M,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
            HAS_BIAS=self.has_bias,
            num_warps=4,
        )
        return out
