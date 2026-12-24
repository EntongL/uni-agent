import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    tl.store(out_ptr + offs, s, mask=mask)


@triton.jit
def _glu_kernel(a_ptr, b_ptr, out_ptr, n_rows, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    a = tl.load(a_ptr + row * K + offs, mask=mask)
    b = tl.load(b_ptr + row * K + offs, mask=mask)
    sig = tl.sigmoid(b)
    tl.store(out_ptr + row * K + offs, a * sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        N = x.numel()
        sin_x = torch.empty_like(x)
        _sin_kernel[(triton.cdiv(N, 1024),)](x, sin_x, N, BLOCK_SIZE=1024)
        y = self.dense(sin_x)
        R, K = y.shape[0], y.shape[1] // 2
        out = torch.empty((R, K), dtype=y.dtype, device=y.device)
        _glu_kernel[(R,)](y, y[:, K:], out, R, K=K, BLOCK_K=triton.next_power_of_2(K))
        return out
