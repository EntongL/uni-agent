import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M):
    N = 128
    HALF = 64
    BM = 64

    pid = tl.program_id(0)
    m_start = pid * BM
    n_all = tl.arange(0, 128)
    h_idx = tl.arange(0, 64)
    m_idx = tl.arange(0, 64)

    x_offsets = m_start + m_idx
    x_tile = tl.load(x_ptr + x_offsets[:, None] * 128 + n_all[None, :])
    x_tile = tl.sin(x_tile)

    w_first = tl.load(w_ptr + h_idx[:, None] * 128 + n_all[None, :])
    w_second = tl.load(w_ptr + (64 + h_idx)[:, None] * 128 + n_all[None, :])

    y_first = tl.dot(x_tile, tl.trans(w_first))
    y_second = tl.dot(x_tile, tl.trans(w_second))

    b_first = tl.load(b_ptr + h_idx)
    b_second = tl.load(b_ptr + 64 + h_idx)
    y_first = y_first + b_first[None, :]
    y_second = y_second + b_second[None, :]

    result = y_first * tl.sigmoid(y_second)

    tl.store(out_ptr + x_offsets[:, None] * 64 + h_idx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)
        grid = (M // 64,)
        _sin_linear_glu_kernel[grid](x, self.dense.weight, self.dense.bias, out, M)
        return out
