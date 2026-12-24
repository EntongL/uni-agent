import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_row_kernel(Xp, Op,
                    C, C2, S, CBS, C2S,
                    BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    s_offs = tl.arange(0, BLOCK_S)
    s_mask = s_offs < S

    in_a = pid_b * CBS + pid_i * S + s_offs
    in_g = in_a + C2 * S
    a = tl.load(Xp + in_a, mask=s_mask, other=0.0)
    g = tl.load(Xp + in_g, mask=s_mask, other=0.0)
    val = a * tl.sigmoid(g)

    o = pid_b * C2S + pid_i * S + s_offs
    tl.store(Op + o, val, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, S = x.shape
        C2 = C // 2
        x = x.contiguous()
        CBS = C * S
        C2S = C2 * S
        out = torch.empty((B, C2S), device=x.device, dtype=x.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        grid = (B, C2)
        _glu_row_kernel[grid](x, out, C, C2, S, CBS, C2S, BLOCK_S=BLOCK_S)
        return out
