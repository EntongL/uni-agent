import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_tril_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    # x: [batch, in_features], w: [out_features, in_features], b: [out_features]
    # out: [batch, out_features]
    pid = tl.program_id(0)
    # grid over batch x out_features tiles
    num_n_tiles = tl.cdiv(out_features, BLOCK_N)
    pid_m = pid // num_n_tiles
    pid_n = pid % num_n_tiles

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < 32  # batch_size
    n_mask = n_off < out_features

    # accumulate over in_features
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < in_features
        # x tile: [BLOCK_M, BLOCK_K]
        x_tile = tl.load(x_ptr + m_off[:, None] * in_features + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w tile: [BLOCK_N, BLOCK_K]  (w is [out_features, in_features])
        w_tile = tl.load(w_ptr + n_off[:, None] * in_features + k_off[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # GELU (tanh approximation)
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    gelu = 0.5 * acc * (1 + tl.math.tanh(inner))

    # tril: zero out where row < col. out is [batch, out_features]
    # row index = m_off, col index = n_off
    tril_mask = m_off[:, None] >= n_off[None, :]
    result = tl.where(tril_mask, gelu, 0.0)

    tl.store(out_ptr + m_off[:, None] * out_features + n_off[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        num_n_tiles = (self.out_features + BLOCK_N - 1) // BLOCK_N
        grid = (x.shape[0] // BLOCK_M * num_n_tiles,)
        _linear_gelu_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
