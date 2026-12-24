import torch
import triton
import triton.language as tl


# Global max-of-floor reduction.
# Fixed persistent grid of 256 programs; each program strides over disjoint
# tiles of the flattened input, keeps a local max, then atomically combines
# into the scalar output (max is an idempotent, deterministic reduction).
# Programs whose starting tile index already exceeds the tile count skip the
# loop and contribute -inf, which is a no-op under atomic_max.
@triton.jit
def _floor_max_reduce(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ntiles = tl.cdiv(N, BLOCK_SIZE)

    local = float("-inf")
    tile = pid
    while tile < ntiles:
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        msk = offs < N
        x = tl.load(X + offs, mask=msk, other=float("-inf"))
        xf = tl.floor(x)
        local = tl.maximum(local, tl.max(xf, 0))
        tile += nprog

    tl.atomic_max(Out, local)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        out.fill_(float("-inf"))

        # Fixed grid of 256 programs as directed; small tile so the 256
        # persistent programs each own real work across the strided loop.
        BLOCK_SIZE = 32
        _floor_max_reduce[(256,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
