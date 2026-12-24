import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (faithful, literal split/cat semantics, x contiguous):
#   x = ceil(x);  parts = split(x, S, dim=1);  out = cat(parts, dim=k)
# S = split_size_or_sections, k = num_channels.
#
# split(dim=1) keeps the (M,C,H) block contiguous; cat(parts, dim=k) inserts a
# NEW axis at index k that indexes the 4D result.  The result shape is:
#     dims 0..k-1 = (M, N//S, C, H)[0:k]
#     dim   k     = S
#     dims k+1..  = (M, N//S, C, H)[k:]
# For the canonical case S==N (split -> 1 chunk, no new axis) this collapses to
# ceil(x).permute(1,2,0,3).reshape(N//S, M*S, C, H) (== ceil(x) when k==1);
# the generic elementwise map below covers every k in [0,4] with one kernel.
# ----------------------------------------------------------------------------


@triton.jit
def _ceil_split_cat_kernel(
    Xp, Op,
    M, N, C, H, S, k, numel,
    N1, MC,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < numel

    # decompose output linear index -> (n2, n1, n0, n3, n4)
    r = offs
    n4 = r % H
    r = r // H
    n3 = r % C
    r = r // C
    n1 = r % M
    r = r // M
    n0 = r % S
    n2 = r // S

    # ---- input linear index li = x(n0, n2, n3, n4) with n1 = row in [0,M) ----
    #   base = (n2*M + n3)*C + n4 ;  li = base + n1*S + n0*S
    # row selection n1 = n1_out + n0_out*M*(k==0 ? 1 : 0)
    #   k==0: row = n1 + n0*M ;  k>=1: row = n1
    row = tl.where(k == 0, n1 + n0 * M, n1)
    li = (n2 * M + n3) * C + n4 + row * S + n0 * S
    x = tl.load(Xp + li, mask=m)
    v = tl.ceil(x)
    tl.store(Op + offs, v, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels
        self.S = int(split_size_or_sections)
        self.k = int(num_channels)

    def forward(self, x):
        x = torch.as_strided(x, x.size(), x.stride(), 0)
        M, N, C, H = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        S = self.S
        k = self.k
        if k < 0:
            k = k + 4

        if N == S:
            # split -> single full chunk: result is the canonical 4D shape
            n2s = N // S
            n1s = M
            n0s = S
            out = torch.empty((n2s, n1s * n0s, C, H), dtype=x.dtype, device=x.device)
            numel = out.numel()
            grid = (triton.cdiv(numel, 1024),)
            _ceil_split_cat_kernel[grid](
                x, out, M, N, C, H, S, k, numel,
                n1s * n0s, M * C, BLOCK_SIZE=1024,
            )
            return out

        # generic split/cat result shape
        dims = [M, N // S, C, H]
        shape = dims[:k] + [S] + dims[k:]
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        numel = out.numel()
        grid = (triton.cdiv(numel, 1024),)
        _ceil_split_cat_kernel[grid](
            x, out, M, N, C, H, S, k, numel,
            (N // S) * S, M * C, BLOCK_SIZE=1024,
        )
        return out
