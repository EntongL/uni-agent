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
        is_x1 = ~is_x2
        c = oc - tl.where(is_x2, C, 0)

        base = b * in_b_stride + h * in_h_stride + w * in_w_stride
        addr = base + c * in_c_stride
        gate_addr = base + (c + C) * in_c_stride

        data1 = tl.load(x1_ptr + addr, mask=mask & is_x1, other=0.0)
        data2 = tl.load(x2_ptr + addr, mask=mask & is_x2, other=0.0)
        gate1 = tl.load(x1_ptr + gate_addr, mask=mask & is_x1, other=0.0)
        gate2 = tl.load(x2_ptr + gate_addr, mask=mask & is_x2, other=0.0)

        data = tl.where(is_x2, data2, data1)
        gate = tl.where(is_x2, gate2, gate1)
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
