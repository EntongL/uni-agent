import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# K1  per-element |(-x) - target| == |x + t|   (mirrors F.l1_loss per-element)
#     One fixed grid of 256 programs; each loops its strided tile via
#     tl.num_programs(0).  Loads/stores are plain tl.load / tl.store.
# ---------------------------------------------------------------------------
@triton.jit
def _neg_l1_absdiff(x_ptr, t_ptr, o_ptr, N,
                    TILE: tl.constexpr, SUB: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    tile_offs = tl.arange(0, TILE)
    for j in range(SUB):
        base = (pid + j * NPROG) * TILE
        offs = base + tile_offs
        m = offs < N
        xv = tl.load(x_ptr + offs, mask=m, other=0.0)
        tv = tl.load(t_ptr + offs, mask=m, other=0.0)
        d = tl.abs(xv + tv)  # |(-x) - t| == |x + t|
        tl.store(o_ptr + offs, d, mask=m)


# ---------------------------------------------------------------------------
# K2  full reduction -> scalar loss.  One program reduces the whole |x+t| buffer
#     in a single tl.sum (no Python-side torch reduce op), divides by numel, and
#     writes the 0-dim float32 loss scalar.
# ---------------------------------------------------------------------------
@triton.jit
def _reduce_mean(o_ptr, loss_ptr, N,
                 SUB: tl.constexpr, SUBTILE: tl.constexpr):
    offs = tl.arange(0, SUBTILE)
    s = tl.zeros((SUBTILE,), dtype=tl.float32)
    for k in range(SUB):
        base = k * SUBTILE
        m = (base + offs) < N
        s += tl.load(o_ptr + base + offs, mask=m, other=0.0)
    total = tl.sum(s)
    tl.store(loss_ptr, total / N)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        N = x.numel()
        xflat = x.reshape(-1)
        tflat = target.reshape(-1)
        dtype = torch.float32
        out = torch.empty((N,), device=dev, dtype=dtype)

        SUBTILE = 1024
        TILE = 32
        SUB = max(1, triton.cdiv(N, TILE))

        loss = torch.empty((), device=dev, dtype=dtype)

        _neg_l1_absdiff[(256,)](xflat, tflat, out, N,
                                TILE=TILE, SUB=SUB, num_warps=4)
        _reduce_mean[(1,)](out, loss, N,
                           SUB=SUB, SUBTILE=SUBTILE, num_warps=8)
        return loss[0]


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = torch.nn.functional.l1_loss(-x, target)
    m = ModelNew(128, 128)
    got = m(x, target)
    print("ref", ref.item(), "got", float(got), "diff", abs(ref.item() - float(got)))
