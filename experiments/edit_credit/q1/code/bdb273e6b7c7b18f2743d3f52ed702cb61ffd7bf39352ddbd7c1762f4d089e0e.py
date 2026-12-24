import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_scatter_kernel(
    input_ptr, index_ptr, src_ptr, out_ptr,
    B, C, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # tile of h, w indices
    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    h_mask = h_off < H
    w_mask = w_off < W
    hw_mask = h_mask[:, None] & w_mask[None, :]

    # index shape (B, 1, H, W) -> for given b, the index value at (b, h, w)
    # index offset: b * (1*H*W) + 0 * (H*W) + h*W + w
    idx_base = pid_b * (H * W)
    idx_vals = tl.load(index_ptr + idx_base + h_off[:, None] * W + w_off[None, :],
                       mask=hw_mask, other=0)
    # idx_vals shape (BLOCK_H, BLOCK_W), values in [0, C)

    # src shape (B, 1, H, W) -> src[b, 0, h, w]
    src_vals = tl.load(src_ptr + idx_base + h_off[:, None] * W + w_off[None, :],
                       mask=hw_mask, other=0.0)

    # For each channel c in [0, C), compute output[b, c, h, w]
    # out[b, c, h, w] = src[b, h, w] if index[b, h, w] == c else ceil(input[b, c, h, w])
    for c in tl.range(0, C):
        # input[b, c, h, w] offset: b*(C*H*W) + c*(H*W) + h*W + w
        in_vals = tl.load(input_ptr + pid_b * (C * H * W) + c * (H * W) + h_off[:, None] * W + w_off[None, :],
                          mask=hw_mask, other=0.0)
        ceiled = tl.ceil(in_vals)
        # where idx_vals == c, use src_vals
        result = tl.where(idx_vals == c, src_vals, ceiled)
        tl.store(out_ptr + pid_b * (C * H * W) + c * (H * W) + h_off[:, None] * W + w_off[None, :],
                 result, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim

    def forward(self, input, index, src):
        B, C, H, W = input.shape
        out = torch.empty_like(input)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _ceil_scatter_kernel[grid](
            input, index, src, out,
            B, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
