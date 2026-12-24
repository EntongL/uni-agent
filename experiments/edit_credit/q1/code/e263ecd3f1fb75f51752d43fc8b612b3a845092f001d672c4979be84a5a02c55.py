import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(x_ptr, out_ptr,
                    W, outW, L, pad_left, pad_right, pad_value,
                    BLOCK_W: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)

    in_col = offs_n - pad_left
    mask = offs_n < outW
    src_mask = mask & (in_col >= 0) & (in_col < W)

    vals = tl.load(x_ptr + pid_m * W + in_col, mask=src_mask, other=0.0)
    is_pad = mask & ~src_mask
    vals = tl.where(is_pad, pad_value, vals)
    res = tl.cos(vals)
    tl.store(out_ptr + pid_m * outW + offs_n, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_value = float(padding_value)

    def forward(self, x):
        L, W = x.shape
        outW = W + self.pad_left + self.pad_right
        x = x.contiguous()
        out = torch.empty((L, outW), dtype=x.dtype, device=x.device)

        BLOCK_W = 256
        grid = (L, triton.cdiv(outW, BLOCK_W))
        _pad_cos_kernel[grid](
            x, out,
            W, outW, L, self.pad_left, self.pad_right, self.pad_value,
            BLOCK_W=BLOCK_W,
        )
        return out
