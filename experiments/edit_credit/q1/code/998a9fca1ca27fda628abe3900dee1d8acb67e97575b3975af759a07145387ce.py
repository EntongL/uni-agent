import torch
import triton
import triton.language as tl


@triton.jit
def _masked_transpose_kernel(
    x_ptr,            # [B, C, H, W] contiguous (CHW)
    cond_ptr,         # [C]
    out_ptr,          # [B, H, W, C] contiguous (BHWC)
    B, C, H, W,
    BLK_H: tl.constexpr,
    BLK_W: tl.constexpr,
    C_BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    ho = tl.program_id(1) * BLK_H + tl.arange(0, BLK_H)  # [BLK_H]
    wo = tl.program_id(2) * BLK_W + tl.arange(0, BLK_W)  # [BLK_W]
    co = tl.arange(0, C_BLOCK)                           # [C_BLOCK]

    cmask_c = co < C
    cmask = cmask_c[None, None, :]          # [1,1,C_BLOCK] broadcast to [H,W,C]

    # 3D element offsets indexed [h, w, c]
    hi = ho[:, None, None]                  # [BLK_H,1,1]
    wi = wo[None, :, None]                  # [1,BLK_W,1]
    ci = co[None, None, :]                  # [1,1,C_BLOCK]

    # source x[b, c, h, w]: b*C*H*W + c*H*W + h*W + w
    src_off = (ci * (H * W)) + (hi * W) + wi  # broadcasts to [BLK_H,BLK_W,C_BLOCK]
    src_ptrs = x_ptr + (pid_b * C * H * W + src_off)
    xvals = tl.load(src_ptrs, mask=cmask, other=0.0)  # [BLK_H,BLK_W,C_BLOCK]

    cond = tl.load(cond_ptr + co)           # [C_BLOCK]
    keepc = (cond < 0)[None, None, :]       # [1,1,C_BLOCK]
    masked = tl.where(keepc, xvals, tl.zeros_like(xvals))

    # dest out[b, h, w, c]: b*H*W*C + h*(W*C) + w*C + c
    dst_off = (hi * (W * C)) + (wi * C) + ci  # [BLK_H,BLK_W,C_BLOCK]
    dst_ptrs = out_ptr + (pid_b * H * W * C + dst_off)
    tl.store(dst_ptrs, masked, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device
        out = torch.empty((B, H, W, C), device=dev, dtype=x.dtype)

        BLK_H = 16
        BLK_W = 16
        C_BLOCK = triton.next_power_of_2(C)
        # grid: (B, H//BLK_H, W//BLK_W) -> keep <= 65535 programs
        # B=16, H/16=16, W/16=16 => 4096 programs
        grid = (B, triton.cdiv(H, BLK_H), triton.cdiv(W, BLK_W))
        _masked_transpose_kernel[grid](
            x, self.condition, out,
            B, C, H, W,
            BLK_H=BLK_H, BLK_W=BLK_W, C_BLOCK=C_BLOCK,
        )
        return out
