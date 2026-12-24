import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_half_kernel(x_ptr, out_ptr, B, C, H, W,
                     in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                     out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                     out_offset, n_out, BLOCK: tl.constexpr):
    # x: (B, 2C, H, W)  out half: (B, C, H, W)
    # out[b, c, h, w] = x[b, c, h, w] * sigmoid(x[b, c + C, h, w])
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for offset in range(pid * BLOCK, n_out, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_out

        w = idx % W
        rem = idx // W
        h = rem % H
        rem2 = rem // H
        c = rem2 % C
        b = rem2 // C

        base = b * in_b_stride + h * in_h_stride + w * in_w_stride
        data = tl.load(x_ptr + base + c * in_c_stride, mask=mask)
        gate = tl.load(x_ptr + base + (c + C) * in_c_stride, mask=mask)
        y = data * tl.sigmoid(gate)

        obase = out_offset + b * out_b_stride + h * out_h_stride + w * out_w_stride
        tl.store(out_ptr + obase + c * out_c_stride, y, mask=mask)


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
        n_out = B * C * H * W
        grid = (256,)

        half = C * H * W  # flattened offset of second half
        out_flat = out.view(-1)

        # First half: from x1
        _glu_half_kernel[grid](
            x1, out_flat, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            0, n_out, BLOCK=BLOCK,
        )
        # Second half: from x2
        _glu_half_kernel[grid](
            x2, out_flat, B, C, H, W,
            x2.stride(0), x2.stride(1), x2.stride(2), x2.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            half, n_out, BLOCK=BLOCK,
        )
        return out
