import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, C, H, W, shift_x, shift_y,
                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    h_mask = h < H
    w_mask = w < W
    mask = h_mask[:, None] & w_mask[None, :]
    # out = roll(roll(x, s), s) => effective shift 2*s
    src_h = (h - shift_x) % H
    src_w = (w - shift_y) % W
    # 2D index matrices
    src_idx = (src_h[:, None] * W) + src_w[None, :]
    dst_idx = (h[:, None] * W) + w[None, :]
    for c in tl.range(0, C):
        val = tl.load(x_ptr + (c * H * W) + src_idx, mask=mask, other=0.0)
        tl.store(out_ptr + (c * H * W) + dst_idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_x, shift_y):
        super(ModelNew, self).__init__()
        self.shift_x = shift_x
        self.shift_y = shift_y

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (H // BLOCK_H, W // BLOCK_W)
        for n in range(N):
            _roll_kernel[grid](
                x[n], out[n], C, H, W, 2 * self.shift_x, 2 * self.shift_y,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )
        return out
