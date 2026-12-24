import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_fp16_kernel(X, M, N, BL: tl.constexpr):
    # mish(x) = x * sigmoid(x); sigmoid via exp (bit-identical to torch's
    # 1/(1+exp(-x))), all in fp16 to match the NPU fp16 mish path.
    o = tl.program_id(0) * BL + tl.arange(0, BL)
    msk = o < N
    x = tl.load(X + o, mask=msk, other=0.0).to(tl.float16)
    sig = 1.0 / (1.0 + tl.exp(-x))
    mm = x * sig
    tl.store(M + o, mm, mask=msk)


@triton.jit
def _avgpool1d_fp16_kernel(M, Out, OL, L, BL: tl.constexpr):
    # avg_pool1d(kernel=2, stride=2): out[b, c] = (m[b, 2c] + m[b, 2c+1]) / 2, fp16.
    # One program per (batch b, c-block). Plain 2D grid, no host-side control flow.
    b = tl.program_id(0)
    c = tl.program_id(1) * BL + tl.arange(0, BL)
    msk = c < OL
    i0 = b * L + 2 * c
    i1 = i0 + 1
    m0 = tl.load(M + i0, mask=msk, other=0.0)
    m1 = tl.load(M + i1, mask=msk, other=0.0)
    res = (m0 + m1) * 0.5
    tl.store(Out + b * OL + c, res, mask=msk)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        N = B * L
        OL = L // 2

        M = torch.empty((N,), dtype=torch.float16, device=x.device)
        _mish_fp16_kernel[(triton.cdiv(N, 256),)](x, M, N, BL=256)

        out = torch.empty((B, OL), dtype=torch.float16, device=x.device)
        _avgpool1d_fp16_kernel[(B, triton.cdiv(OL, 256))](M, out, OL, L, BL=256)
        return out
