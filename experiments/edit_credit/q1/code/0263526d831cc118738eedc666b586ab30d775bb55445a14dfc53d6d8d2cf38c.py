import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    X, Y,
    C, H_in, W_in, H_out, W_out,
    pad_left, pad_top,
    min_val, max_val, pad_val,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // C
    c = pid % C

    h_off = tl.arange(0, BH)
    w_off = tl.arange(0, BW)
    in_h = (h_off - pad_top)[:, None]
    in_w = (w_off - pad_left)[None, :]
    valid = (in_h >= 0) & (in_h < H_in) & (in_w >= 0) & (in_w < W_in)

    in_base = ((row * C + c) * H_in + in_h) * W_in + in_w
    x = tl.load(X + in_base, mask=valid, other=0.0)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    out = tl.where(valid, x, pad_val)

    out_mask = (h_off[:, None] < H_out) & (w_off[None, :] < W_out)
    out_base = ((row * C + c) * H_out + h_off[:, None]) * W_out + w_off[None, :]
    tl.store(Y + out_base, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        H_out = H_in + pad_top + pad_bottom
        W_out = W_in + pad_left + pad_right
        y = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BH = triton.next_power_of_2(H_out)
        BW = triton.next_power_of_2(W_out)
        grid = (N * C,)
        _clamp_pad2d_kernel[grid](
            x, y,
            C, H_in, W_in, H_out, W_out,
            pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BH=BH, BW=BW,
        )
        return y
