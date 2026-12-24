import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N, C, H, W, shift_x, shift_y,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N * C * H * W
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        w = idx % W
        h = (idx // W) % H
        c = (idx // (W * H)) % C
        n = idx // (W * H * C)
        # out = roll(roll(x, s), s) => effective shift 2*s
        src_h = (h - shift_x) % H
        src_w = (w - shift_y) % W
        src_idx = (((n * C + c) * H + src_h) * W + src_w)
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
        _roll_kernel[grid](
            x, out, N, C, H, W, 2 * self.shift_x, 2 * self.shift_y,
            BLOCK=BLOCK,
        )
        return out
