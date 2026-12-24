import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N, C, H, W, shift_x, shift_y,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements
    total = N * C * H * W
    # each program handles a contiguous chunk of the flattened output
    # We loop over tiles of BLOCK elements
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose flat index into n, c, h, w
        w = idx % W
        h = (idx // W) % H
        c = (idx // (W * H)) % C
        n = idx // (W * H * C)
        # source index: out[n,c,h,w] = x[n, c, (h - shift_x) % H, (w - shift_y) % W]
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
            x, out, N, C, H, W, self.shift_x, self.shift_y,
            BLOCK=BLOCK,
        )
        return out
