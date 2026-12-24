import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    x_ptr,          # *fp32 (B, F, S) contiguous
    out_ptr,        # *fp32 (B, H*S) contiguous
    B, F, S, H,     # ints: H = F // 2
    spB_x, spF_x, spS_x,   # input strides
    spB_o, spC_o,          # output strides (row = f*S+s flattened)
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # pid0 -> batch b ; pid1 -> half-feature block fb (covers H features) ; pid2 -> s-block
    b = tl.program_id(0)
    fb = tl.program_id(1)
    sb = tl.program_id(2)

    # Each program handles one (b, f) where f = fb, and a tile of S.
    # We launch H programs in dim1 (one per half-feature f in [0,H)).
    f = fb

    # s tile offset
    s_start = sb * BLOCK_S

    offs_s = s_start + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # input x[b, f, s] and x[b, f+H, s]
    base_a = x_ptr + b * spB_x + f * spF_x
    base_b = x_ptr + b * spB_x + (f + H) * spF_x

    xa = tl.load(base_a + offs_s * spS_x, mask=mask_s, other=0.0)
    xb = tl.load(base_b + offs_s * spS_x, mask=mask_s, other=0.0)

    sig = tl.sigmoid(xb)
    res = xa * sig

    # output out[b, f*S + s]
    col = f * S + offs_s
    out_base = out_ptr + b * spB_o + col * spC_o
    tl.store(out_base, res, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, F, S = x.shape
        H = F // 2
        out = torch.empty((B, H * S), device=x.device, dtype=x.dtype)

        # one program per (b, f); S handled in tiles of BLOCK_S
        BLOCK_S = 128
        s_blocks = triton.cdiv(S, BLOCK_S)

        grid = (B, H, s_blocks)
        _glu_flatten_kernel[grid](
            x, out,
            B, F, S, H,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_S=BLOCK_S,
            BLOCK_C=1,
        )
        return out
