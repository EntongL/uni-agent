import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     C, H, W,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_h = pid_hw * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    m = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    # other is (1, H, W) flattened to (H*W); broadcast across the batch.
    other_f = tl.load(other_ptr + offs, mask=m, other=0.0)

    # Product over C (float32), bit-identical to torch.prod(x, dim=1).
    acc = tl.full((BLOCK_H, BLOCK_W), 1.0, dtype=tl.float32)
    base = x_ptr + pid_n * C * H * W
    for c in range(C):
        vals = tl.load(base + c * H * W + offs, mask=m, other=0.0)
        vals = tl.where(m, vals, 1.0)
        acc = acc * vals

    # Bitwise XOR of the float32 bit patterns. Reinterpret f32<->int32 (bit-exact),
    # widen to int64 (numeric sign-extend), XOR, then reinterpret back to f32.
    # The XOR result has no sign bit set (the sign bits cancel), so this equals the
    # reference's torch.int64 reinterpret -> bitwise_xor -> float32 exactly.
    a_bits = acc.to(tl.int32, bitcast=True).to(tl.int64)
    o_bits = other_f.to(tl.int32, bitcast=True).to(tl.int64)
    res = (a_bits ^ o_bits).to(tl.int32, bitcast=False).to(tl.float32, bitcast=True)

    out_offs = (pid_n * H + offs_h[:, None]) * W + offs_w[None, :]
    tl.store(out_ptr + out_offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.N = input_shape[0]
        self.C = input_shape[1]
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, 1, H, W), dtype=torch.float32, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, triton.cdiv(H, BLOCK_H) * triton.cdiv(W, BLOCK_W))
        _prod_xor_kernel[grid](
            x, self.other, out,
            C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
