import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(Xp, Op,
                        B, C, C2, S,
                        BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_sblk = tl.program_id(2)

    s_offs = pid_sblk * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < S

    # input x is (B, C, S) contiguous: x[b,i,s] flat = b*C*S + i*S + s
    in_base_a = pid_b * (C * S) + pid_i * S
    in_base_b = pid_b * (C * S) + (pid_i + C2) * S

    a = tl.load(Xp + (in_base_a + s_offs), mask=s_mask, other=0.0)
    b = tl.load(Xp + (in_base_b + s_offs), mask=s_mask, other=0.0)

    out = a * tl.sigmoid(b)

    # output (B, C2*S): out[b, j] flat = b*(C2*S) + j ; j = i*S + s
    out_base = pid_b * (C2 * S) + pid_i * S
    tl.store(Op + (out_base + s_offs), out, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, S = x.shape
        C2 = C // 2
        x = x.contiguous()
        out = torch.empty((B, C2 * S), device=x.device, dtype=x.dtype)

        if S <= 128:
            BS = max(16, triton.next_power_of_2(S))
        else:
            BS = 128

        grid = (B, C2, triton.cdiv(S, BS))
        _glu_flatten_kernel[grid](x, out, B, C, C2, S, BLOCK_S=BS)
        return out
