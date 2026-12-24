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
# K2  full scalar-reduce of |x+t| in ONE Triton program: 256 strided blocks of
#     SUBTILE=32 (<=1024 contiguous fp32 tl.sum terms each, no catastrophic
#     8192-term fp32 sum), block-mean accumulated in fp64, scaled to a per-block
#     contribution and summed in fp64, stored fp64 into a 0-dim float32 loss
#     (float64 -> float32 = clean exact conversion to float32-mean).  No Python
#     reduce op (no torch.sum / .div).
# ---------------------------------------------------------------------------
@triton.jit
def _neg_l1_reduce(x_ptr, t_ptr, loss_ptr, N,
                   SUB: tl.constexpr, SUBTILE: tl.constexpr):
    offs = tl.arange(0, SUBTILE)
    scale = (1.0 / N).to(tl.float64) * (SUBTILE * SUB).to(tl.float64)
    acc64 = tl.zeros((SUBTILE,), dtype=tl.float64)
    for k in range(SUB):
        base = k * SUBTILE
        m = (base + offs) < N
        xv = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        tv = tl.load(t_ptr + base + offs, mask=m, other=0.0)
        d = tl.abs(xv + tv)
        cnt = tl.sum(m.to(tl.float32))
        bm = (tl.sum(d) / cnt).to(tl.float64)
        acc64 += (bm * scale).to(tl.float64)
    loss = tl.sum(acc64)
    tl.store(loss_ptr, loss.to(tl.float32))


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
        SUBTILE = 32
        SUB = triton.cdiv(N, SUBTILE)
        n_per = triton.cdiv(N, TILE)

        out = torch.empty(N, device=dev, dtype=dtype)
        loss = torch.empty((), device=dev, dtype=dtype)

        _neg_l1_per_element[(n_per,)](x, target, out, TILE=TILE, num_warps=4)
        _neg_l1_reduce[(1,)](x, target, loss, N, SUB=SUB, SUBTILE=SUBTILE, num_warps=8)
        return loss.float()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = torch.nn.functional.l1_loss(-x, target)
    m = ModelNew(128, 128)
    got = m(x, target)
    print("ref", ref.item(), "got", float(got), "diff", abs(ref.item() - float(got)))
