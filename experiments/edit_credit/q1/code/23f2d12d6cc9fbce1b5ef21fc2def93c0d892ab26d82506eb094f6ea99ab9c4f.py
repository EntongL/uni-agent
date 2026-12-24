import torch
import torch.nn as nn
import triton
import triton.language as tl


def _make_pad2d_where_kernel(cond_fn):
    @triton.jit
    def _pad2d_where_kernel(x_ptr, out_ptr,
                            N, C, H, W,
                            pl, pr, pt, pb,
                            const_val,
                            BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        n_out = N * C * H * W

        mask = offs < n_out
        # row-major: ((n*C + c)*H + h)*W + w
        w = offs % W
        tmp = offs // W
        h = tmp % H
        tmp = tmp // H
        c = tmp % C
        n = tmp // C

        # source index: h_src = h - pt, w_src = w - pl
        h_src = h - pt
        w_src = w - pl
        inside = (h_src >= 0) & (h_src < H) & (w_src >= 0) & (w_src < W) & mask

        src = ((n * C + c) * H + h_src) * W + w_src
        x_val = tl.load(x_ptr + src, mask=inside, other=const_val)

        # evaluate the (torch) condition on the padded value
        cond = cond_fn(x_val)

        y = tl.where(cond, x_val * 2.0, x_val / 2.0)
        tl.store(out_ptr + offs, y, mask=mask)

    return _pad2d_where_kernel


def _make_forward(cond_fn, pad_size, constant_value):
    pl, pr, pt, pb = (int(pad_size[0]), int(pad_size[1]),
                      int(pad_size[2]), int(pad_size[3]))

    def forward(x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H + pt + pb, W + pl + pr),
                          dtype=x.dtype, device=x.device)
        n_out = N * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _make_pad2d_where_kernel(cond_fn)[grid](
            x, out, N, C, H, W, pl, pr, pt, pb, constant_value,
            BLOCK_SIZE=BLOCK_SIZE)
        return out

    return forward


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self._forward = _make_forward(where_condition, pad_size, constant_value)

    def forward(self, x):
        return self._forward(x)
