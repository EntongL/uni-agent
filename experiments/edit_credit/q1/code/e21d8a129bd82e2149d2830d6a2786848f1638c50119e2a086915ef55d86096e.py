import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_crop_kernel(x_ptr, out_ptr, pv_ptr,
                      B, C, H, W, H4, W4,
                      BC, BC4,
                      BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    # out[b, c, r, w] = padded[BC - b*BC4 - c*BC4 - c - b, r + 2, w + 2]
    # padded[pb, pc, pr, pw] = x[ib, ic, ih, iw]
    #   iff 0<=pb<B, 0<=pc<C, 0<=pr<H, 0<=pw<W ; ib=pb, ic=pc, ih=pr-2, iw=pw-2
    #   else pv.
    pid_r = tl.program_id(0)
    pid_bc = tl.program_id(1)

    # per-channel flattened row vector (C*H4 elements) for this batch
    base_row = pid_bc * BC4
    # padded batch index after flip on dims [0,1]
    pb = tl.where(base_row < (B - 1) * BC4, B - 1 - (base_row // BC4), 0)
    pc = tl.where((base_row % BC4) < (C - 1) * H4, C - 1 - (base_row % BC4) // H4, 0)
    ib = tl.where(pb < B, pb, 0)
    ic = tl.where(pc < C, pc, 0)

    row_in = x_ptr + ((ib * C + ic) * H) * W
    row_out = out_ptr + ((pid_bc * H4 + pid_r) * W4)

    for w0 in tl.range(0, W4, BLOCK_W):
        rw = w0 + tl.arange(0, BLOCK_W)
        pw = rw + 2
        iw = pw - 2
        m = (iw >= 0) & (iw < W)
        v = tl.load(row_in + iw, mask=m, other=0.0)
        v = tl.where(m, v, tl.load(pv_ptr))
        tl.store(row_out + rw, v)

    for h0 in tl.range(0, 4, BLOCK_H):
        rr = pid_r + 2 + h0
        ih = rr - 2
        valid = (ih >= 0) & (ih < H)
        rowp_in = x_ptr + ((ib * C + ic) * H + ih) * W
        rowp_out = out_ptr + ((pid_bc * H4 + rr) * W4)
        for w0 in tl.range(0, W4, BLOCK_W):
            rw = w0 + tl.arange(0, BLOCK_W)
            iw = rw
            m = valid & (iw >= 0) & (iw < W)
            vv = tl.load(rowp_in + iw, mask=m, other=0.0)
            vv = tl.where(m, vv, tl.load(pv_ptr))
            tl.store(rowp_out + rw, vv)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        H4 = H + 4
        W4 = W + 4
        out = torch.empty((B, C, H4, W4), device=x.device, dtype=x.dtype)
        pv = torch.tensor([self.pv], device=x.device, dtype=x.dtype)
        BC = C * H
        BC4 = C * H4
        grid = (H4, B)
        _flip_crop_kernel[grid](x, out, pv,
                                B, C, H, W, H4, W4,
                                BC, BC4,
                                BLOCK_W=128, BLOCK_H=1)
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
