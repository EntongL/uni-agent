import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(input_ptr, output_ptr,
                    N, C, H, W,
                    ksize, stride, padding,
                    OH, OW,
                    BLOCK: tl.constexpr):
    # each program handles one output pixel (oh, ow) for a batch of channels
    pid = tl.program_id(0)
    ow = pid % OW
    oh = (pid // OW) % OH
    n = pid // (OH * OW)

    # input row/col ranges for this output pixel
    in_row_start = oh * stride - padding
    in_col_start = ow * stride - padding

    # output layout: [N, C*ksize*ksize, OH*OW]
    # for a given (n, oh, ow), the C*ksize*ksize values are contiguous
    # channel c, kernel (kr, kc) -> index c * ksize*ksize + kr * ksize + kc
    c = tl.arange(0, BLOCK)
    for kc in range(0, ksize):
        for kr in range(0, ksize):
            in_r = in_row_start + kr
            in_c = in_col_start + kc
            # bounds check
            valid_r = (in_r >= 0) & (in_r < H)
            valid_c = (in_c >= 0) & (in_c < W)
            valid = valid_r & valid_c & (c < C)
            # input is [N, C, H, W] contiguous
            # index = n*C*H*W + c*H*W + in_r*W + in_c
            idx = n * C * H * W + c * H * W + in_r * W + in_c
            val = tl.load(input_ptr + idx, mask=valid, other=0.0)
            # output index: n * (C*ksize*ksize) * (OH*OW) + (c*ksize*ksize + kr*ksize + kc) * (OH*OW) + oh*OW + ow
            out_idx = n * (C * ksize * ksize) * (OH * OW) \
                      + (c * ksize * ksize + kr * ksize + kc) * (OH * OW) \
                      + oh * OW + ow
            tl.store(output_ptr + out_idx, val, mask=(c < C))


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step)
        inp = input_tensor.contiguous()
        N, C, H, W = inp.shape
        ksize = self.kernel_size
        stride = self.stride
        padding = self.padding
        OH = (H + 2 * padding - ksize) // stride + 1
        OW = (W + 2 * padding - ksize) // stride + 1
        out = torch.empty((N, C * ksize * ksize, OH * OW), device=inp.device, dtype=inp.dtype)
        grid = (N * OH * OW,)
        _unfold_kernel[grid](inp, out, N, C, H, W, ksize, stride, padding, OH, OW,
                             BLOCK=tl.next_power_of_2(C))
        return x
