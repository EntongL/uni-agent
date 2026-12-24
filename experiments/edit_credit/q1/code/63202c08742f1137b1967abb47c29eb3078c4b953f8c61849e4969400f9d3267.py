import torch
import triton
import triton.language as tl


@triton.jit
def _where_einsum_kernel(
    inp_ptr, cond_ptr, out_ptr,
    B, C, H, W,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    h_start = pid_h * TILE_H
    w_start = pid_w * TILE_W

    h_offsets = h_start + tl.arange(0, TILE_H)
    w_offsets = w_start + tl.arange(0, TILE_W)

    h_mask = h_offsets < H
    w_mask = w_offsets < W
    mask_2d = h_mask[:, None] & w_mask[None, :]

    for c in range(C):
        cond_val = tl.load(cond_ptr + c)
        # Load input tile: inp[b, c, h, w]
        inp_ptrs = inp_ptr + pid_b * C * H * W + c * H * W + h_offsets[:, None] * W + w_offsets[None, :]
        inp_tile = tl.load(inp_ptrs, mask=mask_2d, other=0.0)

        # Apply condition: keep if cond < 0, else 0
        scale = tl.where(cond_val < 0, 1.0, 0.0)
        out_tile = inp_tile * scale

        # Store to output: out[b, h, w, c]
        out_ptrs = out_ptr + pid_b * H * W * C + h_offsets[:, None] * W * C + w_offsets[None, :] * C + c
        tl.store(out_ptrs, out_tile, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), device=x.device, dtype=x.dtype)

        TILE_H = 32
        TILE_W = 32

        grid = (triton.cdiv(H, TILE_H), triton.cdiv(W, TILE_W), B)
        _where_einsum_kernel[grid](
            x, self.condition, out,
            B, C, H, W,
            TILE_H=TILE_H, TILE_W=TILE_W,
        )
        return out
