import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(Xp, Op,
                M,
                C: tl.constexpr,
                BM: tl.constexpr,
                BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_c = pid_c * BC + tl.arange(0, BC)

    mask_m = offs_m < M
    mask_c = offs_c < C
    mask = mask_m[:, None] & mask_c[None, :]

    xbase = Xp + offs_m[:, None] * (2 * C) + offs_c[None, :]
    a = tl.load(xbase, mask=mask, other=0.0)
    b = tl.load(xbase + C, mask=mask, other=0.0)

    out = a * tl.sigmoid(b)
    optr = Op + offs_m[:, None] * C + offs_c[None, :]
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        x = x.contiguous()
        M, F = x.shape
        C = F // 2
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        BM = 16
        BC = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BC))
        _glu_kernel[grid](x, out, M, C, BM, BC)
        return out
