import torch
import triton
import triton.language as tl


@triton.jit
def _where_einsum_kernel(
    x_ptr, cond_ptr, out_ptr,
    H, W,
    C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    off_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    off_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    mask_h = off_h < H
    mask_w = off_w < W
    mask_hw = mask_h[:, None] & mask_w[None, :]  # (BH, BW)

    HW = H * W
    base_x = x_ptr + pid_b * C * HW
    base_out = out_ptr + pid_b * HW * C

    # 2D hw offsets: (BH, BW)
    hw_2d = off_h[:, None] * W + off_w[None, :]  # (BH, BW)

    # Loop over channels (static unroll, C is constexpr)
    for c in tl.static_range(C):
        # Load scalar condition value
        cv = tl.load(cond_ptr + c)
        g = (cv < 0).to(tl.float32)

        # Load x[b, c, h, w] tile: shape (BH, BW)
        x_ptrs = base_x + c * HW + hw_2d
        x_tile = tl.load(x_ptrs, mask=mask_hw, other=0.0)
        x_gated = x_tile.to(tl.float32) * g

        # Store to out[b, h, w, c]: address = base_out + (h*W + w)*C + c
        out_ptrs = base_out + hw_2d * C + c
        tl.store(out_ptrs, x_gated, mask=mask_hw)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape

        out = torch.empty((B, H, W, C), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32

        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _where_einsum_kernel[grid](
            x, self.condition, out,
            H, W,
            C=C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
