import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, S, BLOCK_S: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    base = x_ptr + pid_n * S
    # average of two consecutive positions 2*j, 2*j+1 after mish
    offs = 2 * (pid_s * BLOCK_S + tl.arange(0, BLOCK_S))
    mask = offs < S
    a = tl.load(base + offs, mask=mask, other=0.0)
    b = tl.load(base + offs + 1, mask=mask, other=0.0)
    # mish(z) = z * tanh(ln(1 + exp(z))) = z * sigmoid(2z) * (1 - sigmoid(-2z))
    sig2a = tl.sigmoid(2.0 * a)
    sig2b = tl.sigmoid(2.0 * b)
    sigm2a = tl.sigmoid(-2.0 * a)
    sigm2b = tl.sigmoid(-2.0 * b)
    misha = a * sig2a * (1.0 - sigm2a)
    mishb = b * sig2b * (1.0 - sigm2b)
    res = (misha + mishb) * 0.5
    ooffs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    tl.store(out_ptr + pid_n * (S // 2) + ooffs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, S = x.shape
        out = torch.empty((N, S // 2), dtype=x.dtype, device=x.device)
        BLOCK_S = 128
        grid = (N, triton.cdiv(S // 2, BLOCK_S))
        _mish_avgpool1d_kernel[grid](x, out, N, S, BLOCK_S=BLOCK_S)
        return out
