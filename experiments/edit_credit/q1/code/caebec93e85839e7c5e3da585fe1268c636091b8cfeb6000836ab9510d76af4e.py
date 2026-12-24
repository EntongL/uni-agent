import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, L,
                           BLOCK_T: tl.constexpr):
    # Input shape: (N, L), output shape: (N, L//2)
    # out[n, t] = 0.5 * (mish(x[n, 2t]) + mish(x[n, 2t+1]))
    n = tl.program_id(0)
    t_start = tl.program_id(1) * BLOCK_T
    t_off = t_start + tl.arange(0, BLOCK_T)

    t_mask = t_off < (L // 2)

    idx0 = n * L + 2 * t_off
    idx1 = idx0 + 1

    x0 = tl.load(x_ptr + idx0, mask=t_mask, other=0.0)
    x1 = tl.load(x_ptr + idx1, mask=t_mask, other=0.0)

    # mish(x) = x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    sp0 = tl.log(1.0 + tl.exp(x0))
    e0 = tl.exp(2.0 * sp0)
    m0 = x0 * ((e0 - 1.0) / (e0 + 1.0))

    sp1 = tl.log(1.0 + tl.exp(x1))
    e1 = tl.exp(2.0 * sp1)
    m1 = x1 * ((e1 - 1.0) / (e1 + 1.0))

    res = 0.5 * (m0 + m1)

    out_idx = n * (L // 2) + t_off
    tl.store(out_ptr + out_idx, res, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, L = x.shape
        out_shape = (N, L // 2)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_T = 64
        grid = (N, triton.cdiv(L // 2, BLOCK_T))
        _mish_avgpool1d_kernel[grid](x, out, N, L, BLOCK_T=BLOCK_T)
        return out
