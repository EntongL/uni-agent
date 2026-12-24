import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_prod_kernel(x_ptr, other_ptr, out_ptr, S, HW, N, NPROG):
    # Fixed grid of 256 programs; each program strides over a slice of the
    # (B*HW) outputs.  This keeps coreDim <= 65535 on the Ascend backend.
    for idx in tl.range(tl.program_id(0) * N, tl.program_id(0) * N + N):
        b = idx // HW
        hw = idx % HW

        # ---- product of the S slices for this (b, hw) ----
        acc = tl.cast(1.0, tl.float32)
        for s in tl.range(0, S):
            xp = x_ptr + ((b * S + s) * HW + hw)
            acc = acc * tl.load(xp)

        # ---- bitwise_xor on int64 of the int32-truncated values ----
        # On this backend the only legal float->int64 path is through int32
        # (float64/int64 are unsupported for conversion), so the int64 operands
        # are the sign-extended int32-truncated float32 values.
        prod_i64 = acc.to(tl.int32).to(tl.int64)
        other_i64 = tl.load(other_ptr + hw).to(tl.int32).to(tl.int64)
        res_i64 = prod_i64 ^ other_i64

        # ---- reconstruct float32 from the small int64 result ----
        r = res_i64.to(tl.int32).to(tl.float32)
        tl.store(out_ptr + idx, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, S, H, W = x.shape
        HW = H * W
        x3 = x.contiguous()
        other = self.other.reshape(HW)
        out = torch.empty((B, 1, HW), device=x.device, dtype=torch.float32)

        NPROG = 256
        N = (B * HW + NPROG - 1) // NPROG
        _xor_prod_kernel[(NPROG,)](x3, other, out, S, HW, N, NPROG)
        return out.view(B, 1, H, W)
