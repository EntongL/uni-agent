import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out, numel, D1, D2, D3,
                    B: tl.constexpr, TILES: tl.constexpr, MAX_PER_TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    t = tl.arange(0, B)
    for tile in tl.range(0, TILES):
        base = ((pid * TILES + tile) * B).to(tl.int64)
        offs = base + t.to(tl.int64)
        x = tl.load(X + offs)

        r = offs % D3
        q = offs // D3
        c = q % D2
        q2 = q // D2
        d1 = q2 % D1
        n = q2 // D1

        row = (n * D2 + c) * D3 + r
        v = tl.where(d1 == MAX_PER_TILE, -1e30, x)
        m = tl.max(v, axis=0)
        m = tl.log2(m)
        tl.store(Out + row, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        numel = D0 * D1 * D2 * D3
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        B = 4096                      # consecutive x per tile; B % D1 == 0
        TILES = (numel // B) // 256   # 256 programs * TILES tiles == numel/B
        assert numel % B == 0
        assert TILES >= 1 and (TILES * 256) * B == numel
        assert B % D1 == 0
        _maxlog2_kernel[(256,)](x, out, numel, D1, D2, D3,
                                B=B, TILES=TILES, MAX_PER_TILE=(B - 1))
        return out
