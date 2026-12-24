import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(x_ptr, y_ptr,
                        H, W, OH, OW, numel,
                        pad_l, pad_t, pad_r, pad_b,
                        min_val, max_val, pad_val,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, numel, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        safe = tl.where(mask, offs, 0)

        o = safe
        oc = o // (OH * OW)
        o = o % (OH * OW)
        orow = o // OW
        ocol = o % OW

        h = orow - pad_t
        w = ocol - pad_l
        valid = (h >= 0) & (h < H) & (w >= 0) & (w < W)

        x_idx = (oc * H + h) * W + w
        ok = valid & mask
        v = tl.load(x_ptr + x_idx, mask=ok, other=pad_val)
        v = tl.maximum(v, min_val)
        v = tl.minimum(v, max_val)
        v = tl.where(ok, v, pad_val)

        tl.store(y_ptr + safe, v, mask=mask)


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
        numel = y.numel()

        _clamp_pad2d_kernel[(256,)](
            x, y,
            H, W, OH, OW, numel,
            pad_l, pad_t, pad_r, pad_b,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=256,
        )
        return y
