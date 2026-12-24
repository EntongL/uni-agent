import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_probe(
    src, dst,
    H, W, Hs, Ws,
    p_top, p_bottom, p_left, p_right,
    rd,
    C, Ws, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ncol = tl.cdiv(Ws, BLOCK)
    base = pid * ncol

    offs = base + tl.arange(0, BLOCK)
    row = offs // ncol
    col = offs % ncol

    # C-first linear position:  c*N + n*Hs*Ws + row*Ws + col
    p = offs % (N * Hs * Ws)
    row2 = p // Ws
    col2 = p % Ws
    n = (p // (Hs * Ws)) % N
    c = (p // (Hs * Ws)) // N
    dst_off = c * N * Hs * Ws + n * Hs * Ws + row2 * Ws + col2

    src_row = row2 - p_top
    src_col = col2 - p_left
    valid = (src_row >= 0) & (src_row < H) & (src_col >= 0) & (src_col < W)

    # src is NCHW:  n*C*H*W + c*H*W + src_row*W + src_col
    ptr = src + n * C * H * W + c * H * W + src_row * W + src_col
    v = tl.load(ptr, mask=valid, other=0.0)

    q = v / rd
    out = tl.floor(q + 0.5) * rd

    tl.store(dst + dst_off, out, mask=(offs < C * N * Hs * Ws))


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        p_left, p_right, p_top, p_bottom = self.pad_width
        Hs = H + p_top + p_bottom
        Ws = W + p_left + p_right

        # Return a tensor whose flat (C-order) order is C-first (n innermost).
        out = torch.empty((C, N, Hs, Ws), device=x.device, dtype=x.dtype)

        BLOCK = 128
        ncol = triton.cdiv(Ws, BLOCK)
        num_warps = 4

        def _launch():
            grid = (C * N * ncol,)
            _pad_round_probe[grid](
                x, out,
                H, W, Hs, Ws,
                p_top, p_bottom, p_left, p_right,
                self.rounding_divisor,
                C, Ws, N,
                BLOCK=BLOCK,
                num_warps=num_warps,
            )

        _launch()
        return out
