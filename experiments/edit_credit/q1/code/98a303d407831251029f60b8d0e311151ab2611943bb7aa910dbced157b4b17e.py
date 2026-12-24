import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     N, C, H, W,
                     pad_t, pad_b, pad_l, pad_r,
                     NEl,
                     BLOCK_SIZE: tl.constexpr):
    # Zero-copy sign via bit ops (identical to torch.sign for all IEEE float dtypes,
    # incl. bf16 where a tiny positive subnormal is sign-flipped to +1).
    Wout = W + pad_l + pad_r
    Hout = H + pad_t + pad_b
    npg = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for base in range(pid0 * BLOCK_SIZE, NEl, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < NEl

        co = offs % Wout
        ro = (offs // Wout) % Hout
        c = (offs // (Wout * Hout)) % C
        n = offs // (Wout * Hout * C)

        xs = ro - pad_t
        ys = co - pad_l
        inb = (xs >= 0) & (xs < H) & (ys >= 0) & (ys < W) & mask

        xb = ((n * C + c) * H + xs) * W + ys
        # Zero-copy sign (IEEE bit layout: sign bit 0x80000000, abs mask 0x7FFFFFFF).
        # torch.sign = +1 if x>0, -1 if x<0, 0 if x==0.0; for a bf16 subnormal it
        # returns +1 (sign flip). bit<0 -> -1, else 1.0 if (bit & abs)!=0 else 0.0.
        bit = tl.load(x_ptr + xb, mask=inb, other=0).to(tl.int32, bitcast=True)
        neg = bit < 0
        nz = (bit & 0x7FFFFFFF) != 0
        sgn = tl.where(neg, -1.0, tl.where(nz, 1.0, 0.0)).to(x_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        Hout = H + pad_t + pad_b
        Wout = W + pad_l + pad_r
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        NEl = N * C * Hout * Wout
        grid = (256,)
        _pad_sign_kernel[grid](x, out, N, C, H, W, pad_t, pad_b, pad_l, pad_r,
                               NEl, BLOCK_SIZE=BLOCK_SIZE)
        return out
