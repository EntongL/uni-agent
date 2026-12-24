import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_all_reduce(X, OUT, HW, D1, ROW_BLK: tl.constexpr, D1_BLK: tl.constexpr):
    # X : (N, D1, HW) contiguous logical view of reference input x
    # OUT: (N, HW) bool == torch.all(x, dim=1, keepdim=True) flattened over kept axis
    ow0 = tl.program_id(0) * ROW_BLK
    n = tl.program_id(1)
    HWt = HW
    base = n * (D1 * HWt)

    ow = ow0 + tl.arange(0, ROW_BLK)
    mrow = ow < HWt

    # per-row running AND as int8 (1 == still-all-true)
    keep = tl.full((ROW_BLK,), 1, tl.int8)
    for db in tl.range(0, D1, D1_BLK):
        dcol = db + tl.arange(0, D1_BLK)
        vd = (dcol < D1).to(tl.int8)
        ptrs = X + base + dcol[None, :] * HWt + ow[:, None]
        mask = (vd[None, :] == 1) & (mrow[:, None])
        vals = tl.load(ptrs, mask=mask, other=1)
        nz = (vals != 0).to(tl.int8)               # [ROW_BLK, D1_BLK]
        nz_ok = tl.where(vd[None, :] == 1, nz, 1)  # invalid d -> True (AND identity)
        false_present = tl.max((1 - nz_ok).to(tl.int8), 1)   # [ROW_BLK] int8
        still_true = (false_present == 0).to(tl.int8)
        keep = (keep * still_true).to(tl.int8)
    res = (keep == 1)
    optr = OUT + n * HWt + ow
    tl.store(optr, res, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self._input_dim = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = tuple(x.shape)
        N = shp[0]
        D1 = shp[1]
        tail = shp[2:]
        HW = 1
        for s in tail:
            HW *= int(s)

        out = torch.empty((N, 1) + tuple(tail), dtype=torch.bool, device=x.device)
        out_hw = out.view(N, HW)
        X3 = x.view(N, D1, HW)  # contiguous logical (N, D1, HW)

        ROW_BLK = 256
        ntile = triton.cdiv(HW, ROW_BLK)
        d1_cap = 64
        D1_BLK = max(triton.next_power_of_2(min(D1, d1_cap)), 1)
        grid = (ntile, N)
        _logical_all_reduce[grid](X3, out_hw, HW, D1, ROW_BLK=ROW_BLK, D1_BLK=D1_BLK)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for (bs, d1, h, w) in [(64, 1, 1024, 128), (5, 3, 7, 11), (2, 1, 4, 4)]:
        xi = torch.randn(bs, d1, h, w)
        exp = torch.all(xi, dim=1, keepdim=True)
        m = ModelNew(h * w).eval()
        got = m(xi)
        ok = tuple(got.shape) == tuple(exp.shape) and bool(torch.equal(got, exp))
        print(bs, d1, h, w, "shape", tuple(got.shape), "match", ok)
