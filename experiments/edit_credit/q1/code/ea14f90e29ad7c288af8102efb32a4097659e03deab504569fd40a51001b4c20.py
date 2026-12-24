import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                            M,
                            N: tl.constexpr,
                            BM: tl.constexpr):
    pid = tl.program_id(0)
    m_start = pid * BM
    n_offsets = tl.arange(0, N)
    half = N // 2

    x_offsets = m_start + tl.arange(0, BM)
    x_tile = tl.load(x_ptr + x_offsets[:, None] * N + n_offsets[None, :])
    x_tile = tl.sin(x_tile)

    w_first = tl.load(w_ptr + tl.arange(0, half)[:, None] * N + n_offsets[None, :])
    w_second = tl.load(w_ptr + (half + tl.arange(0, half))[:, None] * N + n_offsets[None, :])

    y_first = tl.dot(x_tile, tl.trans(w_first))
    y_second = tl.dot(x_tile, tl.trans(w_second))

    b_first = tl.load(b_ptr + tl.arange(0, half))
    b_second = tl.load(b_ptr + half + tl.arange(0, half))
    y_first = y_first + b_first[None, :]
    y_second = y_second + b_second[None, :]

    result = y_first * tl.sigmoid(y_second)

    tl.store(out_ptr + x_offsets[:, None] * half + tl.arange(0, half)[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)

        BM = 16
        grid = ((M + BM - 1) // BM,)

        _sin_linear_glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out,
            M, N,
            BM=BM,
        )
        return out
