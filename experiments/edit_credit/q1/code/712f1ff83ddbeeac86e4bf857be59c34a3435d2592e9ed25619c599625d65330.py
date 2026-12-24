import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    Xp, Op,
    B, F, S, H, HS,
    BLOCK_J: tl.constexpr,
):
    # X : (B, F, S) contiguous.  GLU(dim=1) splits F into two halves of H=F//2.
    # out[b, j] for j in [0, H*S): i = j // S, s = j % S
    #   a  = X[b, i, s]
    #   g  = X[b, i + H, s]
    #   out = a * sigmoid(g)
    # Op : (B, H*S)
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    j0 = pid_j * BLOCK_J
    offs_j = j0 + tl.arange(0, BLOCK_J)
    mask_j = offs_j < HS

    i = offs_j // S
    s = offs_j % S

    # source row pointers: X[b, i, s] laid out as X[((b*F + idx)*S) + s]
    # a-index = b*F*S + i*S + s ; g-index = b*F*S + (i+H)*S + s
    base = pid_b * (F * S)
    a_ptrs = Xp + (base + i * S + s)
    g_ptrs = Xp + (base + (i + H) * S + s)

    a = tl.load(a_ptrs, mask=mask_j, other=0.0)
    g = tl.load(g_ptrs, mask=mask_j, other=0.0)

    sig = tl.sigmoid(g)
    res = a * sig

    o_ptrs = Op + pid_b * HS + offs_j
    tl.store(o_ptrs, res, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, F, S = x.shape
        H = F // 2
        HS = H * S
        out = torch.empty((B, HS), device=x.device, dtype=x.dtype)

        BLOCK_J = 128
        # choose block that divides nicely but keep <= 1024 and power-of-2 friendly
        grid = (B, triton.cdiv(HS, BLOCK_J))
        _glu_flatten_kernel[grid](
            x, out,
            B, F, S, H, HS,
            BLOCK_J=BLOCK_J,
        )
        return out
