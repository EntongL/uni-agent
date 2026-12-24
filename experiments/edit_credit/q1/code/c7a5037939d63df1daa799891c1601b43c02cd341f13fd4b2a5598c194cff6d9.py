import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, Other, Out, B, M, N, TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    total_tiles_mn = (M // TILE_M) * (N // TILE_N)
    num_progs = tl.num_programs(0)
    for b in range(B):
        for tile_idx in range(0, total_tiles_mn, num_progs):
            local = pid + tile_idx * num_progs
            if local < total_tiles_mn:
                tm = local // (N // TILE_N)
                tn = local % (N // TILE_N)
                m0 = tm * TILE_M
                n0 = tn * TILE_N
                acc = tl.zeros([TILE_M, TILE_N], dtype=tl.float32) + 1.0
                for d in range(3):
                    ptr = X + ((b * 3 + d) * M + m0) * N + n0
                    tile = tl.load(ptr + tl.arange(0, TILE_M)[:, None] * N + tl.arange(0, TILE_N)[None, :])
                    acc *= tile
                o_ptr = Other + m0 * N + n0
                o_tile = tl.load(o_ptr + tl.arange(0, TILE_M)[:, None] * N + tl.arange(0, TILE_N)[None, :])
                res = (acc.to(tl.int64) ^ o_tile.to(tl.int64)).to(tl.float32)
                out_ptr = Out + (b * M + m0) * N + n0
                tl.store(out_ptr + tl.arange(0, TILE_M)[:, None] * N + tl.arange(0, TILE_N)[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, C, M, N = x.shape
        out = torch.empty((B, 1, M, N), dtype=torch.float32, device=x.device)
        TILE_M = 64
        TILE_N = 64
        _prod_xor_kernel[(256,)](x, self.other, out, B, M, N, TILE_M=TILE_M, TILE_N=TILE_N)
        return out
