import torch
import triton
import triton.language as tl


@triton.jit
def _permute_roll_kernel(
    X_ptr, OUT_ptr,
    OD0, OD1, OD2, OD3,
    x_s0, x_s1, x_s2, x_s3,
    d0, d1, d2, d3,
    TOTAL,
):
    pid = tl.program_id(0)
    o3 = pid % OD3
    tmp = pid // OD3
    o2 = tmp % OD2
    tmp2 = tmp // OD2
    o1 = tmp2 % OD1
    o0 = tmp2 // OD1

    # roll: shifts=(1,-1) on dims (0,1) of permuted tensor
    p0 = (o0 - 1) % OD0
    p1 = (o1 + 1) % OD1
    p2 = o2
    p3 = o3

    # permute mapping: output[i0,i1,i2,i3] = x[j0,j1,j2,j3]
    # where j[d0]=i0, j[d1]=i1, j[d2]=i2, j[d3]=i3
    # After roll: j[d0]=p0, j[d1]=p1, j[d2]=p2, j[d3]=p3
    # So: if d0==0 then j0=p0, elif d1==0 then j0=p1, elif d2==0 then j0=p2, else j0=p3
    # Similarly for j1, j2, j3

    # j0: which p goes to dimension 0 of x?
    # j[k] = p_m where d_m == k
    # j0 = p_m where d_m == 0
    j0 = tl.where(d0 == 0, p0, tl.where(d1 == 0, p1, tl.where(d2 == 0, p2, p3)))
    j1 = tl.where(d0 == 1, p0, tl.where(d1 == 1, p1, tl.where(d2 == 1, p2, p3)))
    j2 = tl.where(d0 == 2, p0, tl.where(d1 == 2, p1, tl.where(d2 == 2, p2, p3)))
    j3 = tl.where(d0 == 3, p0, tl.where(d1 == 3, p1, tl.where(d2 == 3, p2, p3)))

    # Linear index into x (row-major with shape x_s0, x_s1, x_s2, x_s3)
    x_lin = ((j0 * x_s1 + j1) * x_s2 + j2) * x_s3 + j3

    val = tl.load(X_ptr + x_lin)
    tl.store(OUT_ptr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        dims = self.dims
        x_shape = x.shape
        od = tuple(x_shape[d] for d in dims)
        od0, od1, od2, od3 = int(od[0]), int(od[1]), int(od[2]), int(od[3])
        total = od0 * od1 * od2 * od3

        x_flat = x.contiguous().view(-1)
        out = torch.empty(od, dtype=x.dtype, device=x.device)
        out_flat = out.view(-1)

        grid = (total,)
        _permute_roll_kernel[grid](
            x_flat, out_flat,
            od0, od1, od2, od3,
            x_shape[0], x_shape[1], x_shape[2], x_shape[3],
            dims[0], dims[1], dims[2], dims[3],
            total,
        )
        return out
