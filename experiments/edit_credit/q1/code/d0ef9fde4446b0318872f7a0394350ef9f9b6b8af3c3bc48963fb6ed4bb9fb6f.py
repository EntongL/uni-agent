import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Bias, Out,
                M,
                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < M
    x = tl.load(X + row * M + col, mask=mask, other=0.0)
    b = tl.load(Bias + col, mask=mask, other=0.0)
    res = x * tl.sigmoid(x * b)
    tl.store(Out + row * M + col, res, mask=mask)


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
        M = x.shape[1]
        bias = torch.zeros(1, M, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        BLOCK = 64
        grid = (x.shape[0], triton.cdiv(M, BLOCK))
        _glu_kernel[grid](x, bias, out, M, BLOCK=BLOCK)
        return out
