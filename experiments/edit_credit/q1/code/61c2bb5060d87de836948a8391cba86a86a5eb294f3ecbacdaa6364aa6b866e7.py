import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, C, H, W, total, shift_c, shift_h,
                 BLOCK: tl.constexpr):
    # x and out are contiguous flattened (N, C, H, W) tensors.
    # torch.roll(x, shifts=(sx, sy), dims=(1, 2)) applied twice:
    #   dim 1 = C (size C) shifted by sx, dim 2 = H (size H) shifted by sy.
    # out[n, c, h, w] = x[n, (c - 2*sx) % C, (h - 2*sy) % H, w]
    # shift_c = 2*sx % C, shift_h = 2*sy % H
    hw = H * W
    chw = C * H * W
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    for base in range(0, total, stride):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        w = idx % W
        h = (idx // W) % H
        c = (idx // hw) % C
        n = idx // chw
        src_c = (c - shift_c) % C
        src_h = (h - shift_h) % H
        src_idx = n * chw + src_c * hw + src_h * W + w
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
        shift_c = (2 * self.shift_x) % C
        shift_h = (2 * self.shift_y) % H
        _roll_kernel[grid](
            x, out, C, H, W, N * C * H * W, shift_c, shift_h,
            BLOCK=BLOCK,
        )
        return out
