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
    cnt = tl.zeros((MBLK, NBLK), dtype=tl.int32)

    for kb in range(0, K, KBLK):
        kk = kb + rk
        k_mask = kk < K
        xmask = (m_mask[:, None] & k_mask[None, :])
        ymask = (k_mask[:, None] & n_mask[None, :])
        xp = x_ptr + pid_b * M * K + rm[:, None] * K + kk[None, :]
        yp = y_ptr + pid_b * K * N + kk[:, None] * N + rn[None, :]
        x = tl.load(xp, mask=xmask, other=0.0)
        y = tl.load(yp, mask=ymask, other=0.0)
        acc = tl.dot(x, y)
        acc += 0.0 * rm[:, None] + 0.0 * rn[None, :]
        valid = (dim != 1) | m_mask[:, None]
        nz = (acc != 0.0) & valid
        cnt += tl.sum(nz.to(tl.int32), 0)

    optr = out_ptr + pid_b * M + rm
    omask = m_mask
    if dim == 0:
        tl.store(optr, cnt, mask=omask)
    elif dim == 1:
        tl.store(optr, tl.sum(cnt, 0), mask=omask)
    else:
        tl.store(optr + pid_n * NBLK + tl.arange(0, NBLK), cnt[0, :], mask=(rn < N))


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
