import torch
import triton
import triton.language as tl


@triton.jit
def _fuse_max_avg_pool2d(x_ptr, out_ptr,
                         M, C, H, W, OW,
                         BM: tl.constexpr, BC: tl.constexpr,
                         NEG_INF: tl.constexpr):
    # x: (M, C, H, W).  max_pool2d(k=2,s=2) -> avg_pool2d(k=2,s=2)
    # output (M, C, H//4, W//4).
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)
    pid_h = pid_hw // OW
    pid_w = pid_hw % OW

    m_off = pid_m * BM + tl.arange(0, BM)
    c_off = pid_c * BC + tl.arange(0, BC)
    m_mask = m_off < M
    c_mask = c_off < C
    mc = m_mask[:, None] & c_mask[None, :]

    base = x_ptr + m_off[:, None, None, None, None] * (C * H * W) \
        + c_off[None, :, None, None, None] * (H * W)

    # dr,dc in {0,1}  -> 2x2 m2d positions
    dr = tl.arange(0, 2)[:, None]
    dc = tl.arange(0, 2)[None, :]
    # r,c in {0,1}    -> 2x2 within each 2x2 input block
    r = tl.arange(0, 2)[:, None]
    c = tl.arange(0, 2)[None, :]

    # input row = 2*(2*oh+dr) + r   ;  input col = 2*(2*ow+dc) + c
    row = 2 * (2 * pid_h + dr) + r          # (2,2,1,1)
    col = 2 * (2 * pid_w + dc) + c          # (1,1,2,2)
    in_off = row * W + col                  # (2,2,2,2)

    ptr = base[:, :, None, None, None, None] + in_off[None, None, :, :, :, :]
    vals = tl.load(ptr, mask=mc[:, :, None, None, None, None], other=NEG_INF)

    m2d = tl.max(vals, axis=4)   # (BM, BC, 2,2,2) max over c
    m2d = tl.max(m2d, axis=3)    # (BM, BC, 2,2)   max over r  -> m2d[dr,dc]
    avg = tl.sum(m2d, axis=2)    # (BM, BC, 2)
    avg = tl.sum(avg, axis=2) / 4.0   # (BM, BC)

    out_off = pid_h * OW + pid_w
    out_ptr_off = m_off[:, None] * (C * (H // 4) * OW) \
        + c_off[None, :] * ((H // 4) * OW) + out_off
    tl.store(out_ptr + out_ptr_off, avg, mask=mc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, C, H, W = x.shape
        OH = H // 4
        OW = W // 4
        out = torch.empty((M, C, OH, OW), dtype=x.dtype, device=x.device)

        BM = 8
        BC = 4
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BC), OH * OW)
        _fuse_max_avg_pool2d[grid](x, out, M, C, H, W, OW,
                                   BM=BM, BC=BC,
                                   NEG_INF=float('-inf'))
        return out
