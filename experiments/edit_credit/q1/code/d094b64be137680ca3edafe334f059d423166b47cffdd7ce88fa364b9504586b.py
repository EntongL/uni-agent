import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize(X, OUT, B, S, D, P, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    # Reference: x (B, S, D) -> transpose(0,1) -> x_t (S, B, D)
    # F.normalize(x_t, p, dim=0): norm over axis 0 = the S dimension.
    # out[s, b, d] = x[b, s, d] / ( sum_{s'} |x[b, s', d]|^p )^(1/p)
    #
    # grid: (B, num_d_tiles); each program handles one b, one d-tile, over all s.
    b = tl.program_id(0)
    dt = tl.program_id(1)

    d0 = dt * BLOCK_D
    d_off = d0 + tl.arange(0, BLOCK_D)
    d_mask = d_off < D

    s_off = tl.arange(0, BLOCK_S)
    s_mask = s_off < S

    # X layout (B, S, D) contiguous: index(b, s, d) = (b*S + s)*D + d
    ptr = X + (b * (S * D)) + (s_off[:, None] * D) + d_off[None, :]
    mask2 = (s_mask[:, None] & d_mask[None, :])
    tile = tl.load(ptr, mask=mask2, other=0.0)  # (BLOCK_S, BLOCK_D)

    # per-column p-norm over s using exp(p*log(|x|)); guard log(0)
    absx = tl.abs(tile)
    safe = tl.where(absx > 0.0, absx, 1.0)
    powered = tl.exp(P * tl.log(safe))
    powered = tl.where((s_mask[:, None]) & (absx > 0.0), powered, 0.0)
    norm = tl.sum(powered, axis=0)  # (BLOCK_D,)

    safe_n = tl.where(norm > 0.0, norm, 1.0)
    invp = 1.0 / P
    denom = tl.exp(invp * tl.log(safe_n))
    denom = tl.where(norm > 0.0, denom, 1.0)

    out_tile = tile / denom[None, :]

    # OUT layout (S, B, D) contiguous: index(s, b, d) = (s*B + b)*D + d
    out_ptr = OUT + (s_off[:, None] * (B * D)) + (b * D) + d_off[None, :]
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
        BLOCK_S = triton.next_power_of_2(max(1, S))
        num_d_tiles = triton.cdiv(D, BLOCK_D)
        grid = (B, num_d_tiles)
        _transpose_normalize[grid](x, out, B, S, D, P, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
