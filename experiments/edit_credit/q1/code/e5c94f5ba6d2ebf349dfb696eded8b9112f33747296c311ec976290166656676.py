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
    Wout = W + pad_l + pad_r
    Hout = H + pad_t + pad_b
    npg = tl.num_programs(0)
    pid0 = tl.program_id(0)
    odtype = out_ptr.dtype.element_ty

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
        # Compute sign in float32 so tiny fp16 values are not zeroed by the cast,
        # then store back in the (fp16) output dtype to match the golden exactly.
        xv = tl.load(x_ptr + xb, mask=inb, other=0.0).to(tl.float32)
        sgn = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0)).to(odtype)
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
