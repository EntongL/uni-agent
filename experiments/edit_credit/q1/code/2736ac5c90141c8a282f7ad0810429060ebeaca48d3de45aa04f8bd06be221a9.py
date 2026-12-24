import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N, W, S,
                     M: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // S
    s = pid % S
    offs = tl.arange(0, W)
    base = b * N * W + s
    acc = tl.full((W,), 1.0, tl.float32)
    for n in tl.static_range(M):
        row = base + n * W
        vals = tl.load(x_ptr + row + offs)
        acc = acc * vals
    ovals = tl.load(other_ptr + s + offs)
    x_i = acc.to(tl.int64)
    o_i = ovals.to(tl.int64)
    res = tl.bitwise_xor(x_i, o_i)
    outv = res.to(tl.float32)
    tl.store(out_ptr + pid + offs, outv)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        S = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.float32)
        grid = (B * S,)
        _prod_xor_kernel[grid](x, self.other, out, N, W, S, M=N)
        return out
