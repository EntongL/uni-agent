import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N, W, S, T,
                     M: tl.constexpr):
    p = tl.program_id(0)
    for it in tl.range(0, T, tl.num_programs(0)):
        idx = p + it * tl.num_programs(0)
        b = idx // S
        s = idx % S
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
        tl.store(out_ptr + idx * W + offs, outv)


@triton.jit
def _prod_xor_fallback(x_ptr, other_ptr, out_ptr,
                       N, W, S, T,
                       Wp: tl.constexpr, M: tl.constexpr):
    p = tl.program_id(0)
    for it in tl.range(0, T, tl.num_programs(0)):
        idx = p + it * tl.num_programs(0)
        b = idx // S
        s = idx % S
        offs = tl.arange(0, Wp)
        mask = offs < W
        base = b * N * W + s
        acc = tl.full((Wp,), 1.0, tl.float32)
        for n in tl.static_range(M):
            row = base + n * W
            vals = tl.load(x_ptr + row + offs, mask=mask, other=1.0)
            acc = acc * vals
        pi = acc.to(tl.int32)
        oi = tl.load(other_ptr + s * W + offs, mask=mask, other=0)
        r = (pi ^ oi).to(tl.float32, bitcast=True)
        tl.store(out_ptr + idx * W + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        S = H * W
        T = B * S
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.float32)
        grid = (256,)
        if (W & (W - 1)) == 0:
            _prod_xor_kernel[grid](x, self.other, out, N, W, S, T, M=N)
        else:
            Wp = 1 << (W - 1).bit_length()
            _prod_xor_fallback[grid](x, self.other, out, N, W, S, T,
                                     Wp=Wp, M=N)
        return out
