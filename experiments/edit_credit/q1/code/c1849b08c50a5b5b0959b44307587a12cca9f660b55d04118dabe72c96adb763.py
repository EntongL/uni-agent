import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(X, Out, B, C2, S, BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    # C2 = in_features // 2
    # each program handles one (b, i) and loops over S in tiles of BLOCK_S
    offs_s0 = tl.program_id(2) * BLOCK_S
    s_mask = offs_s0 < S
    offs_s = offs_s0 + tl.arange(0, BLOCK_S)

    # x1 = X[b, i, s]; layout X is (B, C, S) contiguous, C = 2*C2
    C = 2 * C2
    x1_ptrs = X + (pid_b * C + pid_i) * S + offs_s
    x2_ptrs = X + (pid_b * C + (pid_i + C2)) * S + offs_s

    x1 = tl.load(x1_ptrs, mask=s_mask, other=0.0)
    x2 = tl.load(x2_ptrs, mask=s_mask, other=0.0)

    res = x1 * tl.sigmoid(x2)

    # out layout (B, C2*S)
    out_off = (pid_b * C2 + pid_i) * S + offs_s
    out_ptrs = Out + out_off
    tl.store(out_ptrs, res, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, C, S = x.shape
        C2 = C // 2
        out = torch.empty((B, C2 * S), device=x.device, dtype=x.dtype)

        BLOCK_S = 128
        # grid: (B, C2, ceil(S / BLOCK_S))
        ns_tiles = triton.cdiv(S, BLOCK_S)
        grid = (B, C2, ns_tiles)
        _glu_flatten_kernel[grid](x, out, B, C2, S, BLOCK_S=BLOCK_S)
        return out
