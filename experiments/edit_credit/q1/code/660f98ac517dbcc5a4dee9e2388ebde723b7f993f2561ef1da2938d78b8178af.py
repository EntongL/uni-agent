import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_kernel(
    in_ptr,
    out_ptr,
    N, C, L,
    OL,            # output length = L // 2
    BLOCK_C: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    o_off = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)

    # input positions for the two pooling taps: 2*o and 2*o+1
    in0_off = 2 * o_off
    in1_off = 2 * o_off + 1

    c_mask = c_off < C
    o_mask = o_off < OL
    mask2d = c_mask[:, None] & o_mask[None, :]

    base = pid_n * (C * L)
    ptr0 = in_ptr + base + c_off[:, None] * L + in0_off[None, :]
    ptr1 = in_ptr + base + c_off[:, None] * L + in1_off[None, :]

    x0 = tl.load(ptr0, mask=mask2d, other=0.0)
    x1 = tl.load(ptr1, mask=mask2d, other=0.0)

    avg = (x0 + x1) * 0.5

    # exact GELU (nn.GELU default): 0.5 * x * (1 + erf(x / sqrt(2)))
    INV_SQRT2 = 0.70710678118654752440
    erf_val = tl.erf(avg * INV_SQRT2)
    gelu = 0.5 * avg * (1.0 + erf_val)

    out_off = pid_n * (C * OL) + c_off[:, None] * OL + o_off[None, :]
    tl.store(out_ptr + out_off, gelu, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        OL = L // 2
        out = torch.empty((N, C, OL), dtype=x.dtype, device=x.device)

        BLOCK_C = 8
        BLOCK_O = 64

        grid = (
            N,
            triton.cdiv(C, BLOCK_C),
            triton.cdiv(OL, BLOCK_O),
        )
        _avgpool_gelu_kernel[grid](
            x, out,
            N, C, L, OL,
            BLOCK_C=BLOCK_C, BLOCK_O=BLOCK_O,
        )
        return out
