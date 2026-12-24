import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    X_ptr, W_ptr, Out_ptr,
    B, C, H, W,              # unpadded x spatial/channel dims
    pH, pW,                  # padded height/width
    pad_h, pad_w,            # pad amounts (top/left == bottom/right)
    value,
    x_stride_b, x_stride_c,
    w_stride_b, w_stride_c,
    out_stride_b, out_stride_c,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * pH * pW

    o = offs % total
    in_bounds = offs < total

    w = o % pW
    c1 = (o // pW) % pH
    c2 = (o // (pW * pH)) % C
    b = o // (pW * pH * C)

    x_idx = c1 - pad_h
    y_idx = w - pad_w
    x_in = (x_idx >= 0) & (x_idx < H) & (y_idx >= 0) & (y_idx < W)

    x_off = b * x_stride_b + c2 * x_stride_c + x_idx * W + y_idx
    x = tl.load(X_ptr + x_off, mask=in_bounds & x_in, other=0.0)
    x = tl.where(x_in, x, value)

    w_off = b * w_stride_b + c2 * w_stride_c + c1 * pW + w
    wt = tl.load(W_ptr + w_off, mask=in_bounds, other=0.0)

    out = wt + x * wt
    tl.store(Out_ptr + w_off, out, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.input_shape = input_shape
        self.weight_shape = weight_shape
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        pH = H + 2 * self.pad_height
        pW = W + 2 * self.pad_width
        out = torch.empty((B, C, pH, pW), device=x.device, dtype=x.dtype)
        total = B * C * pH * pW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            B, C, H, W,
            pH, pW,
            self.pad_height, self.pad_width,
            self.value,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
