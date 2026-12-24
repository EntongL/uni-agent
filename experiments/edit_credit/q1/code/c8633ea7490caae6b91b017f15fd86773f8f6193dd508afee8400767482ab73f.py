import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out,
                      K, L,
                      BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_l = tl.program_id(1)
    c = tl.program_id(2)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    # base pointer for tile within channel c: X[c, offs_k, offs_l]
    ptr = X + (c * K + offs_k[:, None]) * L + offs_l[None, :]
    x = tl.load(ptr)
    val = tl.acos(x)
    out = tl.where(offs_k[:, None] >= offs_l[None, :], val, 0.0)
    tl.store(Out + (c * K + offs_k[:, None]) * L + offs_l[None, :], out)


def _launch(x):
    C, K, L = x.shape
    out = torch.empty_like(x)
    BK, BL = 32, 32
    grid = (triton.cdiv(K, BK), triton.cdiv(L, BL), C)
    _acos_triu_kernel[grid](x, out, K, L, BLOCK_K=BK, BLOCK_L=BL)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        return _launch(x)
