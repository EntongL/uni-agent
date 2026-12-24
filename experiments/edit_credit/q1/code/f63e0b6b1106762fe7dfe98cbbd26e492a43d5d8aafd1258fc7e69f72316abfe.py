import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, H, W, shift_x, shift_y,
                 BLOCK: tl.constexpr):
    # operates on a single (C,H,W) plane; total = H*W
    total = H * W
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    for base in range(0, total, stride):
        idx = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        w = idx % W
        h = idx // W
        src_h = (h - shift_x) % H
        src_w = (w - shift_y) % W
        src_idx = src_h * W + src_w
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
        sx = 2 * self.shift_x
        sy = 2 * self.shift_y
        for n in range(N):
            for c in range(C):
                _roll_kernel[grid](
                    x[n, c], out[n, c], H, W, sx, sy,
                    BLOCK=BLOCK,
                )
        return out
