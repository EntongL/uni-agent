import torch
import triton
import triton.language as tl


@triton.jit
def _fuse_max_avg_pool2d(x_ptr, out_ptr,
                         M, C, H, W, OH, OW,
                         BC: tl.constexpr):
    # x: (M, C, H, W)
    # y = avg_pool2d(k=2,s=2)( max_pool2d(k=2,s=2)(x) )  -> (M, C, H//4, W//4)
    # grid: (M, cdiv(C, BC), OH*OW)
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)
    oh = pid_hw // OW
    ow = pid_hw % OW
    m = pid_m

    c = pid_c * BC + tl.arange(0, BC)
    c_mask = c < C
    # 2x2 inner block offsets
    ir = tl.arange(0, 2)
    ic = tl.arange(0, 2)
    # (2,2) inner in-block spatial offsets: dr*W + dc
    off2 = ir[:, None] * W + ic[None, :]

    # pointer to (m, c, 0, 0)
    base = x_ptr + m * (C * H * W) + c[:, None, None] * (H * W)

    acc = tl.zeros((BC, 2, 2), dtype=x_ptr.dtype.element_ty)
    for dr in tl.static_range(2):
        for dc in tl.static_range(2):
            r0 = 2 * (2 * oh + dr)
            c0 = 2 * (2 * ow + dc)
            # full 2x2 window for this avg-pool position (2*2*2 = 8 elements)
            blk_max = tl.zeros((BC, 2, 2), dtype=x_ptr.dtype.element_ty)
            for r in tl.static_range(2):
                for cc in tl.static_range(2):
                    row = r0 + r
                    col = c0 + cc
                    # per-element linear offsets: row*W + col + dr*W + dc
                    po = row * W + col + off2  # (2,2)
                    p = base + po[None, :, :]  # (BC,2,2)
                    v = tl.load(p, mask=c_mask[:, None, None], other=float('-inf'))
                    blk_max = tl.maximum(blk_max, v)
            acc = acc + blk_max

    # avg-pool: sum over the 2x2 max values, divide by 4 -> (BC,)
    out = tl.sum(tl.sum(acc, axis=1), axis=1) / 4.0

    outp = out_ptr + m * (C * OH * OW) + c * (OH * OW) + (oh * OW + ow)
    tl.store(outp, out, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, C, H, W = x.shape
        OH = H // 4
        OW = W // 4
        out = torch.empty((M, C, OH, OW), dtype=x.dtype, device=x.device)

        # power-of-two block size for tl.arange, >= C
        BC = max(1, 1 << (C - 1).bit_length())
        grid = (M, triton.cdiv(C, BC), OH * OW)
        _fuse_max_avg_pool2d[grid](x, out, M, C, H, W, OH, OW, BC=BC)
        return out
