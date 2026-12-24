import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, R, B, S, N, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: [B, R, S, N] contiguous. Reduce over R (axis 1), broadcast result over S (axis 2).
    # Each program: one batch b, a tile of S, a tile of N.
    pid = tl.program_id(0)
    n_tiles = N // BLOCK_N
    s_tiles = S // BLOCK_S
    b = pid // (n_tiles * s_tiles)
    rem = pid % (n_tiles * s_tiles)
    s_tile = rem // n_tiles
    n_tile = rem % n_tiles

    s_off = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    n_off = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    s_mask = s_off < S
    n_mask = n_off < N
    mask = s_mask[:, None] & n_mask[None, :]

    base = X + b * R * S * N
    acc = tl.zeros((BLOCK_S, BLOCK_N), dtype=tl.float32)
    for r in tl.range(0, R):
        ptr = base + r * S * N + s_off[:, None] * N + n_off[None, :]
        v = tl.load(ptr, mask=mask, other=0.0)
        v = tl.maximum(v, 0.0)
        gelu = v * 0.5 * (1.0 + tl.math.erf(v * 0.7071067811865476))
        acc = tl.maximum(acc, gelu)

    out_ptr = Out + b * S * N + s_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B, R, S, N = shape
        out = torch.empty((B, 1, S, N), device=x.device, dtype=torch.float32)
        BLOCK_S = 64
        BLOCK_N = 128
        grid = (B * (S // BLOCK_S) * (N // BLOCK_N),)
        _relu_gelu_max_kernel[grid](x, out, R, B, S, N, BLOCK_S=BLOCK_S, BLOCK_N=BLOCK_N)
        return out
