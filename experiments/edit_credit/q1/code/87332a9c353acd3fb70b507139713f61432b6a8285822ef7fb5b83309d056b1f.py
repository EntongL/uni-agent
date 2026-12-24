import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + N + offs, mask=mask, other=0.0)
    # GLU(dim=1): first half * sigmoid(second half)
    glu = a * tl.sigmoid(b)
    # fmod with 2.0
    res = glu - tl.floor(glu / 2.0) * 2.0
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    out = res + bias
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3]),
            device=x.device,
            dtype=x.dtype,
        )
        n = out.numel()
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, n, BLOCK=1024,
            num_warps=4,
        )
        return out
