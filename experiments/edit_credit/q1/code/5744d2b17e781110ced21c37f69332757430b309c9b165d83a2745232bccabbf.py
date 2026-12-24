import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cntk_kernel(x_ptr, y_ptr, out_ptr,
                     B, M, N, K,
                     dim,
                     MBLK: tl.constexpr, NBLK: tl.constexpr, KBLK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * MBLK + tl.arange(0, MBLK)
    rn = pid_n * NBLK + tl.arange(0, NBLK)
    rk = tl.arange(0, KBLK)
    m_mask = rm < M
    n_mask = rn < N
    acc = tl.zeros((MBLK, NBLK), dtype=tl.float32)

    for kb in range(0, K, KBLK):
        kk = kb + rk
        k_mask = kk < K
        xmask = (m_mask[:, None] & k_mask[None, :])
        ymask = (k_mask[:, None] & n_mask[None, :])
        xp = x_ptr + pid_b * M * K + rm[:, None] * K + kk[None, :]
        yp = y_ptr + pid_b * K * N + kk[:, None] * N + rn[None, :]
        x = tl.load(xp, mask=xmask, other=0.0)
        y = tl.load(yp, mask=ymask, other=0.0)
        acc = tl.dot(x, y, acc)

    nzmat = (acc != 0.0).to(tl.int32)

    if dim == 2:
        optr = out_ptr + pid_b * M + rm
        tl.store(optr, tl.sum(nzmat, 1), mask=m_mask)
    elif dim == 1:
        optr = out_ptr + pid_b * N + rn
        tl.store(optr, tl.sum(nzmat, 0), mask=n_mask)
    else:
        optr = out_ptr + rm[:, None] * N + rn[None, :]
        tl.atomic_add(optr, nzmat, mask=(m_mask[:, None] & n_mask[None, :]))


def _pow2_atleast(v, lo=16):
    r = lo
    while r < v:
        r *= 2
    return r


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = int(dim)

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dim = self.dim
        out_shape = list(x.shape)
        if dim == 2:
            out_shape.pop(2)
        elif dim == 0:
            out_shape.pop(0)
        else:
            out_shape.pop(1)
        if dim == 0:
            out = torch.zeros(tuple(out_shape), dtype=torch.int64, device=x.device)
        else:
            out = torch.empty(tuple(out_shape), dtype=torch.int64, device=x.device)

        MBLK = _pow2_atleast(M)
        NBLK = _pow2_atleast(N)
        KBLK = _pow2_atleast(K)
        grid = (triton.cdiv(M, MBLK), triton.cdiv(N, NBLK), B)
        _bmm_cntk_kernel[grid](
            x, y, out,
            B, M, N, K,
            dim,
            MBLK=MBLK, NBLK=NBLK, KBLK=KBLK,
        )
        return out
