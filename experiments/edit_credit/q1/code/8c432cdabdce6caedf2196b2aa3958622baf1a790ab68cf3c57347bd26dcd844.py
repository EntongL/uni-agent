import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, B, OUT,
                            nC, nH, nW, total,
                            a,
                            BLOCK: tl.constexpr):
    # Fused PReLU + tril + bias for a (N, C, H, W) tensor.
    # Each program strides over flattened (b, c, h, w) indices.
    # Matches reference:  out = tril(prelu(x)) + bias[c]   (bias broadcasts over h,w).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in range(pid, total, nprog):
        w = idx % nW
        rem = idx // nW
        h = rem % nH
        rem2 = rem // nH
        c = rem2 % nC
        b = rem2 // nC

        ptr = X + b * nC * nH * nW + c * nH * nW + h * nW + w
        x = tl.load(ptr)

        # PReLU with a single (scalar) learned weight.
        prelu = tl.where(x > 0, x, x * a)

        # Lower-triangular mask on the (h, w) spatial dims.
        keep = h >= w
        tri = tl.where(keep, prelu, 0.0)

        # bias[c] is added to every (h, w) element (broadcast over h, w).
        bv = tl.load(B + c)
        out = tri + bv
        tl.store(OUT + b * nC * nH * nW + c * nH * nW + h * nW + w, out)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        xp = x.contiguous()
        bias = self.bias.reshape(C).contiguous()
        out = torch.empty_like(xp)
        total = N * C * H * W
        a = float(self.prelu.weight.reshape(-1)[0].item())
        grid = (256,)
        _prelu_tril_bias_kernel[grid](xp, bias, out, C, H, W, total,
                                      a, BLOCK=1)
        return out
