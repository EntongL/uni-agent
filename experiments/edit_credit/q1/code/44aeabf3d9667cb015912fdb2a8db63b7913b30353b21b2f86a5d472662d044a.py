import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(x_ptr, w_ptr, out_ptr,
                         N, C, H, W, OH, OW,
                         PW, PH, value,
                         BLOCK: tl.constexpr):
    total = N * C * H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(0, total, num_progs):
        idx = base + pid0
        if idx < total:
            n = idx // (C * H * W)
            rem = idx % (C * H * W)
            c = rem // (H * W)
            rem2 = rem % (H * W)
            h = rem2 // W
            w = rem2 % W
            oh = h + PH
            ow = w + PW
            x = tl.load(x_ptr + ((n * C + c) * H + h) * W + w)
            wgt = tl.load(w_ptr + ((n * C + c) * OH + oh) * OW + ow)
            res = x + wgt * x
            tl.store(out_ptr + ((n * C + c) * OH + oh) * OW + ow, res)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        oh = h + 2 * self.pad_height
        ow = w + 2 * self.pad_width
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
        grid = (256,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            n, c, h, w, oh, ow,
            self.pad_width, self.pad_height, self.value,
            BLOCK=1,
        )
        return out
