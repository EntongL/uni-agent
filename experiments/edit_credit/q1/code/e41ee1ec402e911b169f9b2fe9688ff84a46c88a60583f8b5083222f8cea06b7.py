import torch
import triton
import triton.language as tl


@triton.jit
def _triu_count_kernel(R, out_ptr):
    # out[0] = total C = R*(R+1)//2
    # out[1+i] = C[i] = R - (i+1)  (number of selected cols in row i, j in [i, R-1])
    Rtl = tl.load(R).to(tl.int64)
    C = (Rtl * (Rtl + 1)) // 2
    tl.store(out_ptr + 0, C)
    offs = tl.arange(0, 1024)
    mask = offs < Rtl
    rowcount = Rtl - (offs + 1)
    tl.store(out_ptr + 1 + offs, rowcount, mask=mask)


@triton.jit
def _triu_gather_kernel(X, out_ptr, R, C, Ctot, out_len,
                        TILE: tl.constexpr):
    # each program processes a fixed block of out_len (looping with num_programs(0))
    pid = tl.program_id(0)
    Rtl = tl.load(R)
    Ctl = tl.load(C)
    base_off = (pid * TILE).to(tl.int64)
    total = tl.load(out_len).to(tl.int64)
    for k in range(0, total, tl.num_programs(0) * TILE):
        offs = base_off + k + tl.arange(0, TILE)
        omask = offs < total
        offs = tl.where(omask, offs, 0)
        row = tl.zeros([TILE], dtype=tl.int32)
        col = tl.zeros([TILE], dtype=tl.int32)
        for i in tl.static_range(7, -1, -1):
            i32 = tl.full([TILE], i, dtype=tl.int32)
            cum_i = Ctl + i32  # C[i]
            col_cand = offs - cum_i  # candidate col within row i
            inrow = (col_cand >= i32) & (col_cand < Rtl)
            row = tl.where(inrow, i32, row)
            col = tl.where(inrow, col_cand.to(tl.int32), col)
        src = row.to(tl.int64) * Rtl + col.to(tl.int64)
        vals = tl.load(X + src, mask=omask, other=0.0)
        tl.store(out_ptr + offs, vals, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        if x.dim() != 2:
            x = x.reshape(1, -1)
        R, C = x.shape
        devint = torch.empty(1, dtype=torch.int32, device=dev)
        devint.fill_(R)
        Cdev = torch.empty(1, dtype=torch.int32, device=dev)
        Cdev.fill_(C)
        counts = torch.empty(1 + R, dtype=torch.int64, device=dev)
        _triu_count_kernel[(1,)](devint, counts)
        Ctot = counts[0]
        out_len = Ctot.reshape(1)
        out = torch.empty(Ctot, dtype=x.dtype, device=dev)
        TILE = 128
        total = R * C
        grid = (max(1, triton.cdiv(total, TILE)),)
        _triu_gather_kernel[grid](x, out, devint, Cdev, counts, out_len, TILE=TILE)
        return out


if __name__ == "__main__":
    ref = torch.randn(64, 128)
    mask = torch.triu(torch.ones_like(ref)) == 1
    expect = torch.masked_select(ref, mask)
    got = ModelNew()(ref)
    print("shape", tuple(got.shape), "expect", tuple(expect.shape))
    print("equal", torch.equal(got, expect))
    print("diff", (got - expect).abs().max().item())
