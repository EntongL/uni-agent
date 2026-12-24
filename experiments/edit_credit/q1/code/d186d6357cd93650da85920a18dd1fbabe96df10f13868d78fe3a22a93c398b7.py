import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_all_reduce(X, OUT, HW, D1, NROW, ROW_BLK: tl.constexpr, D1_BLK: tl.constexpr):
    # X : (N, D1, HW) contiguous logical view of the reference input
    # OUT: (N, HW) bool  == torch.all(x, dim=1, keepdim=True) flattened over the kept axis
    rowg = tl.program_id(0)          # grid row over total (N*D1_PAD) handled tiles
    n = tl.program_id(1)
    # This program covers one n and a ROW_BLK-wide slice of HW for the reduction.
    HWt = HW
    base = n * (D1 * HWt)

    # We treat HW as tiled across programs along axis 0 within a fixed n.
    # Number of ow-tiles for this n:
    ntile_n = tl.cdiv(HWt, ROW_BLK)
    # Map rowg (global over all n? no, grid axis1 is n) -> local tile index.
    # grid axis0 launched as cdiv(HW, ROW_BLK); rowg indexes ow-tile for this n.
    ow0 = rowg * ROW_BLK
    ow = ow0 + tl.arange(0, ROW_BLK)
    mrow = ow < HWt

    run_true = tl.full((ROW_BLK,), 1, tl.int8)
    dacc = tl.zeros((ROW_BLK, D1_BLK), tl.int8)
    for db in tl.range(0, D1, D1_BLK):
        dcol = db + tl.arange(0, D1_BLK)
        valid_d = dcol < D1
        ptrs = X + base + dcol[None, :] * HWt + ow[:, None]
        mask = (dcol[None, :] < D1) & (mrow[:, None])
        vals = tl.load(ptrs, mask=mask, other=0)
        nz = (vals != 0).to(tl.int8)
        nz_ok = tl.where(valid_d[None, :], nz, 1)  # invalid d treated as True (identity for AND)
        anyfalse_row = tl.min(tl.where(nz_ok == 0, 1, 0), 1)  # 1 if some valid d is false
        run_true = run_true - tl.minimum(anyfalse_row, 1)      # flip to 0 once a false seen
    res = (run_true > 0).to(tl.int8)
    optr = OUT + n * HWt + ow
    tl.store(optr, res != 0, mask=mrow)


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
        # pick a power-of-two D1 block no larger than 64 to keep tiles small
        d1_cap = 64
        if D1 <= d1_cap:
            D1_BLK = max(triton.next_power_of_2(D1), 1)
        else:
            D1_BLK = d1_cap
        grid = (ntile, N)
        _logical_all_reduce[grid](X3, out_hw, HW, D1, N,
                                  ROW_BLK=ROW_BLK, D1_BLK=D1_BLK)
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
