import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(x_ptr, o_ptr,
                           C, D,
                           BLOCK_C: tl.constexpr,
                           BLOCK_D: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    j = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    c_base = x_ptr + offs_c[:, None].to(tl.int64) * D
    c_base_o = o_ptr + offs_c[:, None].to(tl.int64) * (D // 2)

    m_j = j < (D // 2)
    m_c = offs_c < C
    mask = m_j[None, :] & m_c[:, None]

    k2o = 2 * j
    a0 = tl.load(c_base + k2o[None, :], mask=mask, other=0.0)
    a1 = tl.load(c_base + (k2o + 1)[None, :], mask=mask, other=0.0)
    av = (a0 + a1) * 0.5

    av3 = av * av * av
    av5 = av3 * av * av
    t0 = av * (0.079788456020104035 + av3 * (-0.0035675230015828808 + av5 * 0.0000064422200057744014))
    gelu = av + t0 + av * tl.exp(t0)

    tl.store(c_base_o + j[None, :], gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, D = x.shape
        assert N == 1
        D2 = D // 2
        o = torch.empty((N, C, D2), dtype=x.dtype, device=x.device)

        BLOCK_C = 64
        BLOCK_D = 64
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(D2, BLOCK_D))
        _avgpool1d_gelu_kernel[grid](x, o, C, D, BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return o
