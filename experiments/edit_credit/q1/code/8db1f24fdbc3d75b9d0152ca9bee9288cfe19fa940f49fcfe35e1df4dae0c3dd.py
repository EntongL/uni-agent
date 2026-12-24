import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_ln_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr,
    pad_l, pad_r, pad_t, pad_b,
    H, W, C, Mp,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    PH = H + pad_t + pad_b
    PW = W + pad_l + pad_r

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    sh = tl.broadcast_to(h_off[:, None] + pad_t, (BLOCK_H, BLOCK_W))
    sw = tl.broadcast_to(w_off[None, :] + pad_l, (BLOCK_H, BLOCK_W))

    # in-bounds mask for reading source x[n, c, h, w]; out-of-bounds (pad) -> 0.0
    valid = (h_off[:, None] >= pad_t) & (h_off[:, None] < H + pad_t) \
        & (w_off[None, :] >= pad_l) & (w_off[None, :] < W + pad_l)

    src = tl.load(x_ptr + (n * C + c) * H * W + (sh - pad_t) * W + (sw - pad_l),
                  mask=valid, other=0.0)

    # padded value: pad positions are 0.0, interior = loaded value
    padded = tl.where(valid, src, 0.0)

    # LayerNorm over the FULL padded plane (H+pt+pb, W+pl+pr), matching the
    # reference: pad (zeros) participate in the (H,W)-plane LN statistics.
    mean = tl.sum(padded) / Mp
    centered = padded - mean
    var = tl.sum(centered * centered) / Mp
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    w_c = tl.load(w_ptr + c)
    b_c = tl.load(b_ptr + c)
    out = centered * rstd * w_c + b_c
    out = tl.where(valid, out, 0.0)  # pad rows must stay 0

    oh = tl.broadcast_to(h_off[:, None], (BLOCK_H, BLOCK_W))
    ow = tl.broadcast_to(w_off[None, :], (BLOCK_H, BLOCK_W))
    out_idx = (n * C + c) * PH * PW + oh * PW + ow
    tl.store(out_ptr + out_idx, out, mask=valid)


def _launch(x, weight, bias, C, H, W, pad_l, pad_r, pad_t, pad_b, BLOCK_H, BLOCK_W):
    N = x.shape[0]
    PH = H + pad_t + pad_b
    PW = W + pad_l + pad_r
    out = torch.empty((N, C, PH, PW), device=x.device, dtype=x.dtype)
    Mp = float(PH * PW)
    grid = (N, C)
    _zero_pad_ln_kernel[grid](
        x, out, weight, bias,
        pad_l, pad_r, pad_t, pad_b,
        H, W, C, Mp,
        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.padding_tuple = tuple(padding)

    def forward(self, x):
        if not isinstance(x, torch.Tensor) or x.dim() != 4:
            x = self.padding(x)
            x = x.transpose(1, -1)
            x = self.layer_norm(x)
            x = x.transpose(1, -1)
            return x
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        pl, pr, pt, pb = self.padding_tuple
        BLOCK_H = triton.next_power_of_2(H + pt + pb)
        BLOCK_W = triton.next_power_of_2(W + pl + pr)
        return _launch(x, self.layer_norm.weight, self.layer_norm.bias,
                       C, H, W, pl, pr, pt, pb, BLOCK_H, BLOCK_W)
