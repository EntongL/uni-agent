import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(Xp, OUTp, r, RANK,
                    C, S, C_pow2: tl.constexpr, r_const: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    s = (pid // C) % S

    i = tl.arange(0, C_pow2)
    m = i < C

    # source value x[i, s]; masked (i>=C) lanes -> +inf so they never win a min
    val = tl.load(Xp + i * S + s, mask=m, other=float('inf'))
    v = tl.where(m, val, float('inf'))

    # stable rank of each source among the C sources: strictly-less count + tie-break i
    rank_i = tl.sum((v[None, :] < v[:, None]).to(tl.int32), 1) + i
    tl.store(RANK + pid * C_pow2 + i, rank_i)

    # rank of source c in its group -> source index 2*rank_c; its own group value
    rank_c = tl.load(RANK + pid * C_pow2 + c)

    # out[2c+s, j] (j in [0,r)) = sorted[2c + j]; owner = source whose rank == 2c+j
    # (stable argmin by source index, exactly matching stable-sort tie order).
    offs = tl.arange(0, r_const)
    o = rank_c + offs
    oowner = tl.where(m, o, 2 * C)
    ov = tl.where(m, val, float('inf'))
    owner = tl.sum(((rank_i[None, :] == o[:, None]) & m[None, :]).to(tl.int32), 1)
    sel = tl.where(owner[None, :] == i[:, None], ov, float('inf'))
    svals = tl.min(sel, 1)

    tl.store(OUTp + c * (r_const * S) + offs[:, None] * S + s, svals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        B, C, K, S = x.shape
        r = self.repeat_interleave_repeats
        total = r * C
        C_pow2 = triton.next_power_of_2(C)

        xperm = x.permute(0, 3, 1, 2).reshape(B * S, C)
        outp = torch.empty((B * S, total), device=x.device, dtype=x.dtype)
        rankbuf = torch.empty((B * S * C, C_pow2), device=x.device, dtype=torch.int32)

        _ri_sort_kernel[(B * S * C,)](
            xperm, outp, r, rankbuf,
            C, S, C_pow2=C_pow2, r_const=r,
        )

        outp = outp.reshape(B, S, r, C).permute(0, 2, 3, 1)
        return outp.reshape(B, total, K, S)
