import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out,
                      C, K, L,
                      BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_l = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    # 3D offsets: (c, k, l)
    off3 = (offs_c[:, None, None] * K * L
            + offs_k[None, :, None] * L
            + offs_l[None, None, :])

    ptrs = X + off3
    m = (offs_c[:, None, None] < C) & (offs_k[None, :, None] < K) & (offs_l[None, None, :] < L)
    x = tl.load(ptrs, mask=m, other=0.0)
    # acos(x) = atan2(sqrt(max(1-x^2,0)), x)  -- exact on domain [-1,1]
    one_minus = tl.maximum(1.0 - x * x, 0.0)
    y = tl.sqrt(one_minus)
    a = tl.atan2(y, x)
    # torch.triu flattens leading dims: row = c*K + k, col = l; keep where row >= col
    row = offs_c[:, None, None] * K + offs_k[None, :, None]
    triu_mask = (row >= offs_l[None, None, :])
    out = tl.where(triu_mask, a, 0.0)
    out_ptrs = Out + off3
    tl.store(out_ptrs, out, mask=m)


def _launch(x):
    C, K, L = x.shape
    out = torch.empty_like(x)
    BC, BK, BL = 16, 32, 32
    grid = (triton.cdiv(K, BK), triton.cdiv(L, BL))
    _acos_triu_kernel[grid](x, out, C, K, L, BLOCK_C=BC, BLOCK_K=BK, BLOCK_L=BL)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        return _launch(x)
