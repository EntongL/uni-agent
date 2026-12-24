import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize(X, OUT, B, S, D, P, BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    # grid: (S, num_d_tiles)
    s = tl.program_id(0)
    dt = tl.program_id(1)

    d0 = dt * BLOCK_D
    d_off = d0 + tl.arange(0, BLOCK_D)
    d_mask = d_off < D

    b_off = tl.arange(0, BLOCK_B)
    b_mask = b_off < B

    # X layout (B, S, D) contiguous: index(b, s, d) = (b*S + s)*D + d
    ptr = X + (b_off[:, None] * (S * D)) + (s * D) + d_off[None, :]
    mask2 = (b_mask[:, None] & d_mask[None, :])
    tile = tl.load(ptr, mask=mask2, other=0.0)  # (BLOCK_B, BLOCK_D)

    # per-column p-norm over b using exp(p*log(|x|)); guard log(0)
    absx = tl.abs(tile)
    safe = tl.where(absx > 0.0, absx, 1.0)
    logx = tl.log(safe)
    powered = tl.exp(P * logx)
    powered = tl.where((b_mask[:, None]) & (absx > 0.0), powered, 0.0)
    norm = tl.sum(powered, axis=0)  # (BLOCK_D,)

    # denom = norm ** (1/P) = exp((1/P) * log(norm)); guard log(0)
    safe_n = tl.where(norm > 0.0, norm, 1.0)
    invp = 1.0 / P
    denom = tl.exp(invp * tl.log(safe_n))
    denom = tl.where(norm > 0.0, denom, 1.0)

    out_tile = tile / denom[None, :]

    # OUT layout (S, B, D) contiguous: index(s, b, d) = (s*B + b)*D + d
    out_ptr = OUT + (s * B) * D + (b_off[:, None] * D) + d_off[None, :]
    tl.store(out_ptr, out_tile, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        P = float(self.p)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        BLOCK_B = triton.next_power_of_2(max(1, B))
        num_d_tiles = triton.cdiv(D, BLOCK_D)
        grid = (S, num_d_tiles)
        _transpose_normalize[grid](x, out, B, S, D, P, BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D)
        return out
