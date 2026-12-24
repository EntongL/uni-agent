import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(input_ptr, output_ptr,
                    N, C, H, W,
                    ksize, stride, padding,
                    out_h, out_w,
                    BLOCK_KC: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (n, oh, ow) position
    # Total positions: N * out_h * out_w
    pos = pid
    if pos >= N * out_h * out_w:
        return

    n = pos // (out_h * out_w)
    rem = pos % (out_h * out_w)
    oh = rem // out_w
    ow = rem % out_w

    col = oh * out_w + ow

    # for each (c, kh, kw) in the filter, compute value
    # C * ksize * ksize total rows
    for kc_block in range(0, C * ksize * ksize, BLOCK_KC):
        kc_offsets = kc_block + tl.arange(0, BLOCK_KC)
        kc_mask = kc_offsets < C * ksize * ksize
        c = kc_offsets // (ksize * ksize)
        kh = (kc_offsets % (ksize * ksize)) // ksize
        kw = kc_offsets % ksize

        # input coordinates
        ih = oh * stride - padding + kh
        iw = ow * stride - padding + kw

        # bounds check
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & kc_mask

        # input index: ((n * C + c) * H + ih) * W + iw
        in_idx = ((n * C + c) * H + ih) * W + iw
        val = tl.load(input_ptr + in_idx, mask=valid, other=0.0)

        # output is 3D: (N, C*ksize*ksize, out_h*out_w)
        # flattened index: n * (C*ksize*ksize) * (out_h*out_w) + kc * (out_h*out_w) + col
        out_idx = n * (C * ksize * ksize) * (out_h * out_w) + kc_offsets * (out_h * out_w) + col
        tl.store(output_ptr + out_idx, val, mask=kc_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step)
        N, C, H, W = input_tensor.shape
        ksize = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_h = (H + 2 * padding - ksize) // stride + 1
        out_w = (W + 2 * padding - ksize) // stride + 1
        output = torch.empty((N, C * ksize * ksize, out_h * out_w),
                             device=input_tensor.device, dtype=input_tensor.dtype)

        BLOCK_KC = 16
        grid = (N * out_h * out_w,)
        _unfold_kernel[grid](
            input_tensor, output,
            N, C, H, W,
            ksize, stride, padding,
            out_h, out_w,
            BLOCK_KC=BLOCK_KC,
        )
        return output
