import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, N, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(0, N, BLOCK * tl.num_programs(0)):
        idx = (pid * BLOCK + off + tl.arange(0, BLOCK))
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0)
        y = tl.load(X + idx + half, mask=mask, other=0.0)
        g = x * tl.sigmoid(y)
        g = tl.fmod(g, 2.0)
        b = tl.load(Bias + idx, mask=mask, other=0.0)
        tl.store(Out + idx, g + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3],
                          dtype=x.dtype, device=x.device)
        N = out.numel()
        half = N
        BLOCK = 1024
        grid = (256,)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, N, half, BLOCK=BLOCK)
        return out
