import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     H, W,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h2 = offs_h[:, None]
    w2 = offs_w[None, :]
    flat2 = h2 * W + w2
    mask2 = (offs_h < H)[:, None] & (offs_w < W)[None, :]

    # product over dim=1 (3 channels)
    one = tl.full((BLOCK_H, BLOCK_W), 1.0, tl.float32)
    acc = tl.full((BLOCK_H, BLOCK_W), 1.0, tl.float32)
    base = x_ptr + row * (3 * H * W)
    for c in tl.static_range(3):
        vals = tl.load(base + c * (H * W) + flat2, mask=mask2, other=0.0)
        acc = acc * vals
    # acc = product of the three channel values

    # replicate reference exactly:
    #   prod.float32 -> int64 (trunc) -> bitwise_xor(other.int64) -> float32
    # float->int64->float is lossless for float32 with |v| < 2**24, and the
    # XOR operates on the low 32 bits (float32 bit pattern) since high 32 bits
    # are 0 for these magnitudes.  We emulate this in float64 so the XOR is a
    # true 64-bit op (no 32-bit integer XOR truncation in Triton).
    x_i = acc.to(tl.int64)          # truncation, matches torch float->int64
    oi = tl.load(other_ptr + flat2, mask=mask2, other=0).to(tl.int64)
    xor_i = (x_i.to(tl.float64) ^ oi.to(tl.float64)).to(tl.int64)
    out_f = xor_i.to(tl.float32)

    tl.store(out_ptr + row * (H * W) + flat2, out_f, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _prod_xor_kernel[grid](
            x, self.other, out,
            H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
