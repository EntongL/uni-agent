import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_v3_kernel(
    X_ptr, OUT_ptr,
    M, N,
    xsm, xsn,
    osm, osn,
    cond_val,
    s0, s1,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    cn = pid_n * BN + tl.arange(0, BN)
    mask = (rm < M)[:, None] & (cn < N)[None, :]

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    # out[r, c] = x[(r + s0) % M, (c + s1) % N]
    src_r = (rm + s0) % M
    src_c = (cn + s1) % N

    x = tl.load(X_ptr + src_r[:, None] * xsm + src_c[None, :] * xsn, mask=mask)
    # torch.where(x > cond, x, cond) == max(x, cond)
    y = tl.maximum(x, cond_val)
    tl.store(OUT_ptr + rm[:, None] * osm + cn[None, :] * osn, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        cond_val = float(self.condition_tensor)
        s0 = self.shift[0]
        s1 = self.shift[1]
        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _where_roll_v3_kernel[grid](
            x, out,
            M, N,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            cond_val,
            s0, s1,
            BM=BM, BN=BN,
        )
        return out
