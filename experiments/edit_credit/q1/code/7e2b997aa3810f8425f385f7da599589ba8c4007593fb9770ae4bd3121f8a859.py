import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad3d_kernel(
    x_ptr, out_ptr,
    N, C, D, H, W,
    pad_d, pad_h, pad_w,
    out_d, out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Output shape: (N, C, out_d, out_h, out_w), flattened over (d, h, w)
    # grid: (N*C, out_d * out_h * out_w)
    nc = tl.program_id(0)
    flat = tl.program_id(1)

    n = nc // C
    c = nc % C

    # Decompose flat index over (out_d, out_h, out_w)
    d = flat // (out_h * out_w)
    rem = flat % (out_h * out_w)
    h = rem // out_w
    w = rem % out_w

    # Map output coords to input coords (clamp for replication)
    in_d = tl.minimum(tl.maximum(d - pad_d, 0), D - 1)
    in_h = tl.minimum(tl.maximum(h - pad_h, 0), H - 1)
    in_w = tl.minimum(tl.maximum(w - pad_w, 0), W - 1)

    in_idx = ((n * C + c) * D + in_d) * H * W + in_h * W + in_w
    val = tl.load(x_ptr + in_idx)

    out_idx = nc * out_d * out_h * out_w + flat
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
        grid = (N * C, out_d * out_h * out_w)
        _replication_pad3d_kernel[grid](
            x, out, N, C, D, H, W,
            pad_d, pad_h, pad_w,
            out_d, out_h, out_w,
            BLOCK=1,
        )
        return out
