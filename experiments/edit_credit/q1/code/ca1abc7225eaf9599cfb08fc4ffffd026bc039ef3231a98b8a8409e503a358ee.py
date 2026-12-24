import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(Xp, Op, M, K2, BLOCK_SIZE: tl.constexpr):
    # X is (M, 2*K2) contiguous. GLU on last dim: out[m, j] = ceil(x[m, j]) * sigmoid(ceil(x[m, j + K2]))
    # Output is (M, K2).
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_j = pid_j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_row = pid_m

    # a-part index: (m_row, offs_j); b-part index: (m_row, offs_j + K2)
    a_ptrs = Xp + m_row * (2 * K2) + offs_j
    b_ptrs = Xp + m_row * (2 * K2) + offs_j + K2

    mask_j = offs_j < K2

    a_raw = tl.load(a_ptrs, mask=mask_j)
    b_raw = tl.load(b_ptrs, mask=mask_j)

    a = tl.ceil(a_raw)
    b = tl.ceil(b_raw)

    # sigmoid(b) = 1 / (1 + exp(-b))
    sig = 1.0 / (1.0 + tl.exp(-b))
    res = a * sig

    o_ptrs = Op + m_row * K2 + offs_j
    tl.store(o_ptrs, res, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, Kfull = x.shape
        K2 = Kfull // 2

        out = torch.empty((M, K2), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(K2, BLOCK_SIZE))
        _ceil_glu_kernel[grid](x, out, M, K2, BLOCK_SIZE=BLOCK_SIZE)
        return out
