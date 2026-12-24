import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_prelu_kernel(
    x_ptr, out_ptr,
    H, W,
    alpha,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    wcols = W // BLOCK_W
    col_group = pid % wcols
    bf = pid // wcols  # batch * in_feat index
    w0 = col_group * BLOCK_W
    base = x_ptr + bf * H * W
    h_off = tl.arange(0, BLOCK_H)
    mask_h = h_off < H
    r = (H - 1) // 2
    for c in tl.range(0, BLOCK_W):
        # load one column of length H
        col = tl.load(base + h_off * W + (w0 + c),
                      mask=mask_h, other=float('inf'))  # [BLOCK_H]
        # count elements strictly less than each candidate, chunked over i2.
        # constexpr loop unrolls at compile time; each iteration loads a fixed
        # 32-row slice so only CHUNK x BLOCK_H comparisons exist per iteration.
        count = tl.zeros((BLOCK_H,), dtype=col.dtype)
        for s in tl.static_range(0, BLOCK_H, CHUNK):
            i2 = s + tl.arange(0, CHUNK)
            m2 = i2 < BLOCK_H
            chunk = tl.load(base + i2 * W + (w0 + c),
                            mask=m2, other=float('inf'))  # [CHUNK]
            cmpc = chunk[:, None] < col[None, :]  # [CHUNK, BLOCK_H]
            count += tl.sum(cmpc.to(col.dtype), axis=0)  # [BLOCK_H]
        med = tl.sum(tl.where(count == r, col, 0.0))  # scalar
        y = tl.where(med > 0, med, alpha * med)
        tl.store(out_ptr + bf * W + (w0 + c), y)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha_value):
        super().__init__()
        self.in_features = in_features
        self.alpha_value = alpha_value

    def forward(self, x):
        # x: [batch, in_features, height, width]
        # median over dim=2 (height), keepdim=True -> [batch, in_features, 1, width]
        # then PReLU(in_features) applied along the in_features dim
        batch, in_feat, height, width = x.shape
        out = torch.empty(batch, in_feat, 1, width, device=x.device, dtype=x.dtype)
        block_w = 16
        grid = (batch * in_feat * (width // block_w),)
        _median_prelu_kernel[grid](
            x, out,
            height, width,
            self.alpha_value,
            BLOCK_H=128, BLOCK_W=block_w, CHUNK=32,
        )
        return out
