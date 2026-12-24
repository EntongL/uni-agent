import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    return tl.log(1.0 + tl.exp(x))


@triton.jit
def _mish(x):
    return x * tl.tanh(_softplus(x))


@triton.jit
def mish_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    M,      # batch size
    N,      # input sequence length (even)
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    # output position j covers input 2j and 2j+1
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < (N // 2)

    # x[m, 2*j] and x[m, 2*j+1]
    x0 = tl.load(x_ptr + offs_m[:, None] * N + 2 * offs_n[None, :],
                 mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x1 = tl.load(x_ptr + offs_m[:, None] * N + 2 * offs_n[None, :] + 1,
                 mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    y0 = _mish(x0)
    y1 = _mish(x1)

    out = (y0 + y1) * 0.5

    out_offs = offs_m[:, None] * (N // 2) + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + out_offs, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N // 2), dtype=x.dtype, device=x.device)

        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N // 2, BN))
        mish_avgpool1d_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
