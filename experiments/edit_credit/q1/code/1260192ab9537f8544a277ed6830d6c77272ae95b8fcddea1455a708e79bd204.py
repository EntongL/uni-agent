import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(x1_ptr, x2_ptr, out_ptr, B, C, H, W,
                    in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                    out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                    n_out, BLOCK: tl.constexpr):
    # x1, x2: (B, 2C, H, W); out: (B, 2C, H, W)
    # out[b, oc, h, w] = GLU of (x1 if oc < C else x2)
    #   = data * sigmoid(gate) where data/gate come from the selected input.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for offset in range(pid * BLOCK, n_out, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_out

        w = idx % W
        rem = idx // W
        h = rem % H
        rem2 = rem // H
        oc = rem2 % (2 * C)
        b = rem2 // (2 * C)

        is_x2 = oc >= C
        c = oc - tl.where(is_x2, C, 0)

        data_ptr = tl.where(is_x2, x2_ptr, x1_ptr)
        base = b * in_b_stride + h * in_h_stride + w * in_w_stride
        data = tl.load(data_ptr + base + c * in_c_stride, mask=mask)
        gate = tl.load(data_ptr + base + (c + C) * in_c_stride, mask=mask)
        y = data * tl.sigmoid(gate)

        obase = b * out_b_stride + h * out_h_stride + w * out_w_stride
        tl.store(out_ptr + obase + oc * out_c_stride, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        C = C2 // 2
        out = torch.empty((B, 2 * C, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 256
        n_out = out.numel()
        grid = (256,)

        _glu_cat_kernel[grid](
            x1, x2, out, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            n_out, BLOCK=BLOCK,
        )
        return out
