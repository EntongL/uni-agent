import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_inner_kernel(
    x_ptr, out_ptr,
    C, H, W,
    oH, oW,
    oSb, oSc, oSh, oSw,
    pad_l, pad_t,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    """Each program handles one (batch, channel, row) of the source feature map
    and writes the clamped row into the corresponding row of the padded output
    (the inner region).  Out-of-bounds columns are masked; the surrounding
    border rows/cols are filled with the constant padding value elsewhere."""
    pid = tl.program_id(0)
    # pid encodes (b, c, r) with r fastest, then c, then b.
    r = pid % H
    tmp = pid // H
    c = tmp % C
    b = tmp // C

    base_out = out_ptr + b * oSb + c * oSc + (r + pad_t) * oSh
    offs = tl.arange(0, BLOCK_SIZE)
    col = offs + pad_l
    src_col = offs
    mask = (offs < W)
    x = tl.load(x_ptr + b * (C * H * W) + c * (H * W) + r * W + src_col,
                mask=mask, other=0.0)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    tl.store(base_out + col * oSw, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_l = pad_size[0]
        self.pad_r = pad_size[1]
        self.pad_t = pad_size[2]
        self.pad_b = pad_size[3]
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        H2 = H + self.pad_t + self.pad_b
        W2 = W + self.pad_l + self.pad_r

        out = torch.full((B, C, H2, W2), self.padding_value,
                         dtype=x.dtype, device=x.device)

        if H > 0 and W > 0 and C > 0 and B > 0:
            oSb = C * H2 * W2
            oSc = H2 * W2
            oSh = W2
            oSw = 1
            BLOCK_SIZE = triton.next_power_of_2(W)
            grid = (B * C * H,)
            _clamp_pad_inner_kernel[grid](
                x, out,
                C, H, W,
                H2, W2,
                oSb, oSc, oSh, oSw,
                self.pad_l, self.pad_t,
                self.min_val, self.max_val,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
