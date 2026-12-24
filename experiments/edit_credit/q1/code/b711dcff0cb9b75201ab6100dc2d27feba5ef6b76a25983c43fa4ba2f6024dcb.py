import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    src_ptr,
    dst_ptr,
    B,
    C,
    H,
    W,
    pad_t,
    pad_b,
    pad_l,
    pad_r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    Hp = H + pad_t + pad_b
    Wp = W + pad_l + pad_r
    total = B * C * Hp * Wp
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for _ in range(0, (total - pid * BLOCK_SIZE - 1) // BLOCK_SIZE + 1):
        m = offs < total
        r = offs
        w = r % Wp
        r = r // Wp
        h = r % Hp
        r = r // Hp
        c = r % C
        b = r // C

        inw = w - pad_l
        inh = h - pad_t
        inside = (inw >= 0) & (inw < W) & (inh >= 0) & (inh < H)
        src_flat = b * (C * H * W) + c * (H * W) + inh * W + inw
        v = tl.load(src_ptr + src_flat, mask=m & inside, other=0.0)
        s = tl.where(v > 0, 1, tl.where(v < 0, -1, 0))
        tl.store(dst_ptr + offs, s, mask=m)
        offs += nprog * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        Hp = H + pt + pb
        Wp = W + pl + pr
        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)
        total = B * C * Hp * Wp
        BLOCK_SIZE = 1024
        _pad_sign_kernel[(256,)](
            x, out, B, C, H, W, pt, pb, pl, pr, BLOCK_SIZE
        )
        return out
