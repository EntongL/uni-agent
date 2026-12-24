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
    pi = acc.to(tl.int32)
    oi = tl.load(other_ptr + s + offs).to(tl.int32)
    # exact 32-bit XOR (no sign inversion, no width change) via a bounded bit loop
    r = tl.zeros((W,), tl.int32)
    for k in tl.static_range(32):
        pk = pi >> k
        ok = oi >> k
        bit = (pk ^ ok) & 1
        r = r | (bit << k)
    outv = r.to(tl.float32, bitcast=True)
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
        _prod_xor_kernel[(B * S,)](x, self.other, out, N, W, S, M=N)
        return out
