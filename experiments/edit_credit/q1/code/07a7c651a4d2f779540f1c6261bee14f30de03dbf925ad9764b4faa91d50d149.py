import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_rot90_kernel(
    X, OUT,
    sizes_p, sx_p, so_p,
    ndim, d0, d1, kk,
    total_out,
    BLK: tl.constexpr, MAXD: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    omask = offs < total_out

    di = tl.arange(0, MAXD)
    dimvalid = di < ndim

    xsz = tl.load(sizes_p + di, mask=dimvalid, other=1)
    so_d0 = tl.load(sizes_p + d0)
    so_d1 = tl.load(sizes_p + d1)
    # out sizes: out[d0]=x[d1], out[d1]=x[d0], others same
    osz = tl.where(di == d0, so_d1, xsz)
    osz = tl.where(di == d1, so_d0, osz)

    # element strides for OUT decomposition (row-major): stride_elem[d]=total_out//prefixprod_le[d]
    cprod_le = tl.cumprod(tl.where(dimvalid, osz, 1), 0)
    cprod_le_safe = tl.where(cprod_le == 0, 1, cprod_le)
    stride_elem = total_out // cprod_le_safe

    lin = offs[:, None]
    se_b = stride_elem[None, :]
    osz_b = osz[None, :]
    coord = (lin // se_b) % osz_b  # (BLK,MAXD) out coords

    R = so_d0
    C = so_d1
    km1 = kk % 4

    scol_d0 = tl.sum(tl.where(di[None, :] == d0, coord, 0), 1)
    scol_d1 = tl.sum(tl.where(di[None, :] == d1, coord, 0), 1)

    if km1 == 0:
        sd0 = scol_d0
        sd1 = scol_d1
    elif km1 == 1:
        sd0 = scol_d1
        sd1 = C - 1 - scol_d0
    elif km1 == 2:
        sd0 = R - 1 - scol_d0
        sd1 = C - 1 - scol_d1
    else:
        sd0 = R - 1 - scol_d1
        sd1 = scol_d0

    src_coord = tl.where(di[None, :] == d0, sd0[:, None],
                         tl.where(di[None, :] == d1, sd1[:, None], coord))

    xs_e = tl.load(sx_p + di, mask=dimvalid, other=0)
    os_e = tl.load(so_p + di, mask=dimvalid, other=0)

    x_off = tl.sum(src_coord * xs_e[None, :], 1)
    o_off = tl.sum(coord * os_e[None, :], 1)

    xv = tl.load(X + x_off, mask=omask, other=0.0)
    yv = tl.exp(xv.to(tl.float32)) - 1.0
    tl.store(OUT + o_off, yv, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, rotation_dims, rotation_k):
        super(ModelNew, self).__init__()
        self.rotation_dims = tuple(rotation_dims)
        self.rotation_k = rotation_k

    def forward(self, x):
        ndim = x.dim()
        d0 = int(self.rotation_dims[0])
        d1 = int(self.rotation_dims[1])
        kk = int(self.rotation_k)

        sizes = torch.tensor(list(x.shape), dtype=torch.int64, device=x.device)
        sx = torch.tensor(list(x.stride()), dtype=torch.int64, device=x.device)

        oshape = list(x.shape)
        oshape[d0], oshape[d1] = oshape[d1], oshape[d0]
        out = torch.empty(oshape, dtype=x.dtype, device=x.device)
        so = torch.tensor(list(out.stride()), dtype=torch.int64, device=x.device)

        total_out = out.numel()
        BLK = 128
        MAXD = 8
        grid = (triton.cdiv(total_out, BLK),)
        _expm1_rot90_kernel[grid](
            x, out, sizes, sx, so,
            ndim, d0, d1, kk,
            total_out,
            BLK=BLK, MAXD=MAXD,
        )
        return out
