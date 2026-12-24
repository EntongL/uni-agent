import torch
import triton
import triton.language as tl


@triton.jit
def _kernel_sub_clamp_isin(X_ptr, Y_ptr, Z_ptr, O_ptr,
                           nx, nz, mn, mx,
                           BI: tl.constexpr, BZ: tl.constexpr):
    pid = tl.program_id(0)
    lo = pid * BI
    rng_i = tl.arange(0, BI)
    rng_z = tl.arange(0, BZ)
    ix = lo + rng_i
    mx_i = ix < nx

    xv = tl.load(X_ptr + ix, mask=mx_i, other=0.0)
    yv = tl.load(Y_ptr + ix, mask=mx_i, other=0.0)
    d = xv - yv
    d = tl.where(d < mn, mn, d)
    d = tl.where(d > mx, mx, d)

    hit = tl.zeros([BI], dtype=tl.int1)
    for zs in range(0, nz, BZ):
        zz = zs + rng_z
        mz = zz < nz
        zv = tl.load(Z_ptr + zz, mask=mz, other=0.0)
        cmp_mat = tl.broadcast_to(d[:, None], (BI, BZ)) == tl.broadcast_to(zv[None, :], (BI, BZ))
        cmp_mat = tl.where(tl.broadcast_to(mz[None, :], (BI, BZ)), cmp_mat, 0)
        row_hit = tl.max(cmp_mat.to(tl.int1), axis=1)
        hit = hit | row_hit

    tl.store(O_ptr + ix, hit.to(tl.uint8), mask=mx_i)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super(ModelNew, self).__init__()
        self.min_value = float(min_value)
        self.max_value = float(max_value)

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        nd = x.numel()
        nzv = z.numel()
        xf = x.contiguous().view(-1)
        yf = y.contiguous().view(-1)
        zf = z.contiguous().view(-1)
        BFZ = triton.next_power_of_2(nzv)
        if BFZ < 2:
            BFZ = 2
        if BFZ > 2048:
            BFZ = 2048
        BFI = 32
        nf = triton.cdiv(nd, BFI)
        bufr8 = torch.empty((nd,), dtype=torch.uint8, device=x.device)
        _kernel_sub_clamp_isin[(nf,)](xf, yf, zf, bufr8, nd, nzv,
                                      self.min_value, self.max_value,
                                      BI=BFI, BZ=BFZ, num_warps=1)
        tv_bool = bufr8.view(torch.bool)
        return tv_bool.view(shp)
