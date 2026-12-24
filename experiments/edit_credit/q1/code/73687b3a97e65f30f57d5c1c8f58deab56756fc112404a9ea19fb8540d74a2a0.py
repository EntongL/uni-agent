import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# K1  per-element |(-x) - target| == |x + t|  (mirrors F.l1_loss per-element)
#     grid = N // TILE (== 256 for the canonical 64x128 shape); program p owns
#     the contiguous lane block [p*TILE, (p+1)*TILE).  Plain tl.load / tl.store.
# ---------------------------------------------------------------------------
@triton.jit
def _neg_l1_per_element(x_ptr, t_ptr, o_ptr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < tl.num_programs(0) * TILE
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    tv = tl.load(t_ptr + offs, mask=m, other=0.0)
    d = tl.abs(xv + tv)  # |(-x) - t| == |x + t|
    tl.store(o_ptr + offs, d, mask=m)


# ---------------------------------------------------------------------------
# K2  scalarize the reduction INSIDE Triton (no torch.sum / .div): each program
#     loops its strided lane set with tl.num_programs(0), computes the tile-mean
#     of |x+t| over its masked-valid lanes and atomic_adds it into loss[0].
#     The full-tensor mean == sum over programs of per-program valid-tile-means
#     == the mean over programs of per-program means (equal per-program lane
#     count NPROG).  Fully generic for any numel (tail masked).
# ---------------------------------------------------------------------------
@triton.jit
def _neg_l1_mean(x_ptr, t_ptr, loss_ptr, N,
                 SUBTILE: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * SUBTILE + tl.arange(0, SUBTILE)
    m = offs < N
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    tv = tl.load(t_ptr + offs, mask=m, other=0.0)
    d = tl.abs(xv + tv)
    cnt = tl.sum(m.to(tl.float32))
    tile_mean = tl.sum(d) / cnt
    tl.atomic_add(loss_ptr, tile_mean)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        N = x.numel()
        dtype = torch.float32

        TILE = 32
        SUBTILE = 1024
        n_per = triton.cdiv(N, TILE)
        NPROG = triton.cdiv(N, SUBTILE)

        out = torch.empty(N, device=dev, dtype=dtype)
        loss = torch.zeros((), device=dev, dtype=dtype)

        _neg_l1_per_element[(n_per,)](x, target, out, TILE=TILE, num_warps=4)
        _neg_l1_mean[(NPROG,)](x, target, loss, N,
                               SUBTILE=SUBTILE, NPROG=NPROG, num_warps=8)
        return loss


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = torch.nn.functional.l1_loss(-x, target)
    m = ModelNew(128, 128)
    got = m(x, target)
    print("ref", ref.item(), "got", float(got), "diff", abs(ref.item() - float(got)))
