import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elem_k(INF, OUTF, HW, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    n = tl.program_id(1)
    i = pid0 * BLOCK + tl.arange(0, BLOCK)
    m = i < HW
    v = tl.load(INF + n * HW + i, mask=m)
    r = (v != 0)
    tl.store(OUTF + n * HW + i, r, mask=m)


@triton.jit
def _all_dim1_tile(X, OUT, HW, D1, OW_BLOCK: tl.constexpr, D1_BLOCK: tl.constexpr):
    pid_ow = tl.program_id(0)
    n = tl.program_id(1)
    ow = pid_ow * OW_BLOCK + tl.arange(0, OW_BLOCK)
    base = n * (D1 * HW)
    running = tl.full((OW_BLOCK,), 1, tl.int8)
    for db in tl.range(0, D1, D1_BLOCK):
        dcol = db + tl.arange(0, D1_BLOCK)
        ptrs = X + base + dcol[None, :] * HW + ow[:, None]
        dm = dcol[None, :] < D1
        vals = tl.load(ptrs, mask=dm, other=1)
        nzv = tl.where(dm, (vals != 0), True)
        colmin = tl.min(tl.where(nzv, 1, 0).to(tl.int8), 1)  # [OW_BLOCK], 0 if any d false
        running = running & colmin
    optr = OUT + n * HW + ow
    tl.store(optr, running.to(tl.int8) != 0)


@triton.jit
def _all_dim1_loop(X, OUT, HW, D1, OW_BLOCK: tl.constexpr):
    pid_ow = tl.program_id(0)
    n = tl.program_id(1)
    ow = pid_ow * OW_BLOCK + tl.arange(0, OW_BLOCK)
    base = n * (D1 * HW)
    acc = tl.full((OW_BLOCK,), 1, tl.int8)
    for d in tl.range(0, D1):
        ptrs = X + base + d * HW + ow
        v = tl.load(ptrs)
        nz = (v != 0).to(tl.int8)
        acc = acc & nz
    optr = OUT + n * HW + ow
    tl.store(optr, acc.to(tl.int8) != 0)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        N = orig_shape[0]
        D1 = orig_shape[1]
        HW = 1
        for s in orig_shape[2:]:
            HW *= s

        out = torch.empty((N, 1) + tuple(orig_shape[2:]), dtype=torch.bool, device=x.device)
        outflat = out.reshape(N, HW)
        Xsrc = x.reshape(N, D1, HW)

        if D1 == 1:
            _elem_k[(triton.cdiv(HW, 512), N)](Xsrc, outflat, HW, BLOCK=512)
        else:
            OW_BLOCK = 256
            num_ow_blocks = triton.cdiv(HW, OW_BLOCK)
            grid = (num_ow_blocks, N)
            if D1 <= 128:
                DB = max(triton.next_power_of_2(D1), 1)
                _all_dim1_tile[grid](Xsrc, outflat, HW, D1, OW_BLOCK=OW_BLOCK, D1_BLOCK=DB)
            else:
                _all_dim1_loop[grid](Xsrc, outflat, HW, D1, OW_BLOCK=OW_BLOCK)

        return self.identity(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    bs, d1, h, w = 64, 1, 1024, 128
    ref_in = torch.randn(bs, 1, h, w)
    expected = torch.all(ref_in, dim=1, keepdim=True)
    m = ModelNew(h * w).eval()
    got = m(ref_in)
    print("shape", tuple(got.shape), "dtype", got.dtype, "match", bool(torch.equal(got, expected)))
