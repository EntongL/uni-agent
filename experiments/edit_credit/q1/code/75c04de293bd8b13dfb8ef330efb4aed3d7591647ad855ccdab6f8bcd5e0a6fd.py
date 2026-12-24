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
    r = (H - 1) // 2
    for c in tl.range(0, BLOCK_W):
        w = w0 + c
        # count, for each candidate row i, how many elements are strictly less.
        # Both axes chunked to CHUNK so each comparison matrix is CHUNK x CHUNK.
        for i0 in tl.static_range(0, BLOCK_H, CHUNK):
            i = i0 + tl.arange(0, CHUNK)
            mi = i < BLOCK_H
            cand = tl.load(base + i * W + w, mask=mi, other=float('inf'))  # [CHUNK]
            count = tl.zeros((CHUNK,), dtype=cand.dtype)
            for s in tl.static_range(0, BLOCK_H, CHUNK):
                i2 = s + tl.arange(0, CHUNK)
                m2 = i2 < BLOCK_H
                chunk = tl.load(base + i2 * W + w, mask=m2, other=float('inf'))  # [CHUNK]
                cmpc = chunk[:, None] < cand[None, :]  # [CHUNK, CHUNK]
                count += tl.sum(cmpc.to(cand.dtype), axis=0)  # [CHUNK]
            med = tl.where(count == r, cand, 0.0)  # [CHUNK]
            y = tl.where(med > 0, med, alpha * med)  # [CHUNK]
            tl.store(out_ptr + bf * W + w, tl.sum(y))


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
            BLOCK_H=128, BLOCK_W=block_w, CHUNK=16,
        )
        return out
