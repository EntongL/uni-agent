import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(x_ptr, y_ptr,
                        H, W, OH, OW,
                        pad_l, pad_t, pad_r, pad_b,
                        min_val, max_val, pad_val,
                        C, C_per,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    orow = pid // OW
    ocol = pid % OW

    h = orow - pad_t
    w = ocol - pad_l

    valid = (h >= 0) & (h < H) & (w >= 0) & (w < W)

    base = (orow * OW + ocol)
    for oc0 in range(0, C, C_per):
        offs = tl.arange(0, BLOCK_SIZE)
        cidx = oc0 + offs
        cmask = cidx < C
        x_idx = (cidx * H + h) * W + w
        ok = valid & cmask
        v = tl.load(x_ptr + x_idx, mask=ok, other=pad_val)
        v = tl.maximum(v, min_val)
        v = tl.minimum(v, max_val)
        v = tl.where(ok, v, pad_val)
        y_idx = cidx * (OH * OW) + base
        tl.store(y_ptr + y_idx, v, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        OH = H + pad_t + pad_b
        OW = W + pad_l + pad_r

        y = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * OH * OW,)

        _clamp_pad2d_kernel[grid](
            x, y,
            H, W, OH, OW,
            pad_l, pad_t, pad_r, pad_b,
            self.min_val, self.max_val, self.padding_value,
            C, 1,
            BLOCK_SIZE=1,
        )
        return y
