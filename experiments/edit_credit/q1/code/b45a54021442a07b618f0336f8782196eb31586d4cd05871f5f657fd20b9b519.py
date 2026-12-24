import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    C0,
    C1,
    C2,
    SP,
    divisor,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    sb = tl.program_id(2)

    offs = sb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < SP

    # x is (B, C0, SP) contiguous
    val = tl.load(x_ptr + (b * C0 + c) * SP + offs, mask=mask) / divisor

    # Broadcast scalar channel values (condition is uniform, so no block mask needed)
    t1val = tl.load(t1_ptr + (c - C0))
    val = tl.where(c < C1, t1val, val)

    t2val = tl.load(t2_ptr + (c - C1))
    val = tl.where(c < C1, val, t2val)

    tl.store(out_ptr + (b * C2 + c) * SP + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C0, H, W = x.shape
        n1 = self.tensor1.shape[0]
        n2 = self.tensor2.shape[0]
        C1 = C0 + n1
        C2 = C1 + n2
        SP = H * W

        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        # Cap spatial sub-blocks so total grid (B * C2 * SB) stays <= 65535.
        SB = max(1, min(triton.cdiv(SP, 1024), 63))
        BLOCK = triton.cdiv(SP, SB)

        _div_cat_kernel[(B, C2, SB)](
            x, self.tensor1, self.tensor2, out,
            C0, C1, C2, SP, self.divisor,
            BLOCK=BLOCK,
        )
        return out
