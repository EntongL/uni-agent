import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr,
    out_ptr,
    in_h, in_w,
    out_h, out_w,
    pt, pb, pl, pr,
    N, C,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    out_rows = N * C * out_h
    total = out_rows * out_w
    base = pid * BLOCK_SIZE

    for s in tl.range(base, total, npg * BLOCK_SIZE):
        idx = s + tl.arange(0, BLOCK_SIZE)
        r = idx // out_w
        c = idx - r * out_w
        n = r // (C * out_h)
        rem = r - n * (C * out_h)
        cch = rem // out_h
        ch = cch // out_h
        h = cch - ch * out_h
        w = c

        valid = idx < total
        # interior region only: sign of original; pad region is zero
        src_ok = (h >= pt) & (h < (pt + in_h)) & (w >= pl) & (w < (pl + in_w))
        ok = valid & src_ok

        src_h = h - pt
        src_w = w - pl
        src_idx = ((n * C + ch) * in_h + src_h) * in_w + src_w

        x = tl.load(in_ptr + src_idx, mask=ok, other=0.0)
        sgn = tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))
        y = tl.where(src_ok, sgn, 0.0)
        tl.store(out_ptr + idx, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        out_h = H + pt + pb
        out_w = W + pl + pr
        x = x.contiguous()
        out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _pad_sign_kernel[(256,)](
            x, out,
            H, W, out_h, out_w,
            pt, pb, pl, pr,
            N, C,
            BLOCK_SIZE,
        )
        return out
