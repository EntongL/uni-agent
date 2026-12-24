import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, H, W, total, shift_x, shift_y,
                 BLOCK: tl.constexpr):
    # x and out are contiguous flattened (N*C*H*W) tensors.
    # For each flat index, decompose into (nc, h, w) where nc = n*C + c.
    # plane = H*W. nc = idx // plane; rem = idx % plane; h = rem // W; w = rem % W.
    # source within the same (n,c) plane: src_h=(h-shift_x)%H, src_w=(w-shift_y)%W.
    plane = H * W
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    for base in range(0, total, stride):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        nc = idx // plane
        rem = idx % plane
        h = rem // W
        w = rem % W
        src_h = (h - shift_x) % H
        src_w = (w - shift_y) % W
        src_idx = nc * plane + src_h * W + src_w
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_x, shift_y):
        super(ModelNew, self).__init__()
        self.shift_x = shift_x
        self.shift_y = shift_y

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        sx = (2 * self.shift_x) % H
        sy = (2 * self.shift_y) % W
        _roll_kernel[grid](
            x, out, H, W, N * C * H * W, sx, sy,
            BLOCK=BLOCK,
        )
        return out
