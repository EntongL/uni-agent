import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad3d_kernel(
    x_ptr, out_ptr,
    N, C, D, H, W,
    pad_d, pad_h, pad_w,
    BLOCK: tl.constexpr,
):
    # Output shape: (N, C, D + 2*pad_d, H + 2*pad_h, W + 2*pad_w)
    out_d = D + 2 * pad_d
    out_h = H + 2 * pad_h
    out_w = W + 2 * pad_w

    n = tl.program_id(0)
    c = tl.program_id(1)
    d = tl.program_id(2)
    h = tl.program_id(3)
    w = tl.program_id(4)

    # Map output coords to input coords (clamp for replication)
    in_d = tl.minimum(tl.maximum(d - pad_d, 0), D - 1)
    in_h = tl.minimum(tl.maximum(h - pad_h, 0), H - 1)
    in_w = tl.minimum(tl.maximum(w - pad_w, 0), W - 1)

    # Input is contiguous: index = ((n*C + c)*D + in_d)*H*W + in_h*W + in_w
    in_idx = ((n * C + c) * D + in_d) * H * W + in_h * W + in_w
    val = tl.load(x_ptr + in_idx)

    # Output index
    out_idx = ((n * C + c) * out_d + d) * out_h * out_w + h * out_w + w
    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        pad_d, pad_h, pad_w, pad_d2, pad_h2, pad_w2 = self.pad
        N, C, D, H, W = x.shape
        out_d = D + pad_d + pad_d2
        out_h = H + pad_h + pad_h2
        out_w = W + pad_w + pad_w2
        out = torch.empty((N, C, out_d, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (N, C, out_d, out_h, out_w)
        _replication_pad3d_kernel[grid](
            x, out, N, C, D, H, W,
            pad_d, pad_h, pad_w,
            BLOCK=1,
        )
        return out
