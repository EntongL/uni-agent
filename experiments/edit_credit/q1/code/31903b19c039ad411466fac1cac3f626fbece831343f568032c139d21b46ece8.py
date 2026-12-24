import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    in_ptr, out_ptr,
    total_in, total_out,
    N, C, H_in, W_in,
    H_out, W_out,
    pw1, ph1,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out

    # output linear index -> (n, c, h_out, w_out)
    w = offs % W_out
    tmp = offs // W_out
    h = tmp % H_out
    tmp = tmp // H_out
    c = tmp % C
    n = tmp // C

    # padded -> original
    w_in = w - pw1
    h_in = h - ph1
    valid = (w_in >= 0) & (w_in < W_in) & (h_in >= 0) & (h_in < H_in)

    # input linear index (n, c, h_in, w_in)
    in_idx = ((n * C + c) * H_in + h_in) * W_in + w_in
    in_idx = tl.where(valid, in_idx, 0)

    val = tl.load(in_ptr + in_idx, mask=mask & valid, other=0.0)
    val = val * 0.017453292519943295 * radian_scaling
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        pw1 = self.pad_width_1
        ph1 = self.pad_height_1
        pw2 = self.pad_width_2
        ph2 = self.pad_height_2
        H_out = H_in + ph1 + ph2
        W_out = W_in + pw1 + pw2
        x = x.contiguous()
        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)
        total_out = N * C * H_out * W_out
        total_in = N * C * H_in * W_in
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            total_in, total_out,
            N, C, H_in, W_in,
            H_out, W_out,
            pw1, ph1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    return [torch.randn(64, 1, 128, 256)]


def get_init_inputs():
    return [1, 1, 2, 2, 0.0174532925]
