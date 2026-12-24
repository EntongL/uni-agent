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
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h_off = pid_h * BLK_H + tl.arange(0, BLK_H)
    w_off = pid_w * BLK_W + tl.arange(0, BLK_W)
    c_off = tl.arange(0, C_BLOCK)

    c_mask = c_off < C
    # keep all C lanes valid; masked reads give dummy for c>=C, masked writes skip them
    src_mask = c_mask[None, None, :]  # [1,1,C_BLOCK]

    # source x[b, c, h, w] -> gather over c for each (h,w)
    # index: b*C*H*W + c*H*W + h*W + w
    base_b = pid_b * C * H * W
    hbase = h_off[:, None] * W + w_off[None, :]  # [BLK_H, BLK_W]
    src_ptrs = x_ptr + (base_b + c_off[None, None, :] * (H * W) + hbase[:, :, None])
    xvals = tl.load(src_ptrs, mask=c_mask[None, None, :], other=0.0)  # [BLK_H, BLK_W, C_BLOCK]

    cond = tl.load(cond_ptr + c_off)  # [C_BLOCK]
    keep = cond < 0  # [C_BLOCK]
    keep_mask = keep[None, None, :]
    masked = tl.where(keep_mask, xvals, 0.0)

    # dest out[b, h, w, c]: b*H*W*C + h*(W*C) + w*C + c
    dbase = pid_b * H * W * C
    dest_ptrs = out_ptr + (dbase + h_off[:, None] * (W * C) + w_off[None, :] * C
                           + c_off[None, None, :])
    tl.store(dest_ptrs, masked, mask=c_mask[None, None, :])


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
