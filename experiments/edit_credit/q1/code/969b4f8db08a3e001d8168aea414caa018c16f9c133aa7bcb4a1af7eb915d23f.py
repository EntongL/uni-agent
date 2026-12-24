import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(x_ptr, out_ptr, N, D, S, NUMOUT,
                    BC: tl.constexpr, BS: tl.constexpr):
    # Reference (torch):  y[n, 0, d, s] = log2( max_c x[n, c, d, s] )
    # i.e. reduce over the C axis (dim=1) then log2.  Golden numel = N*D*S
    # == x.numel() // C == 33554432.
    #
    # x is contiguous [N, C, D, S]; each (n, d) plane is a contiguous block
    # of C*S floats, and the C-reduce collapses it to [S].  We keep a SMALL
    # 1D grid of 256 programs (never min()-wrapped, far below the 65535
    # coreDim limit) and let each program loop over its share of the N*D*S
    # output elements in tiles of (BC * BS) via tl.num_programs(0).
    #
    # For output element out[m] (m = ((n*D + d)*S + s)):  x index =
    # ((n*C + c)*D + d)*S + s = base + c*D*S, where base = n*(C*D*S) +
    # d*S + s.  So for one (n, d, s), the C-reduce neighbours sit at
    # base + c*(D*S) for c in [0, C)  ->  a contiguous 2D block [C, S].
    # tl.max over that block's C axis gives the per-s plane max; log2.
    offs_c = tl.arange(0, BC)
    offs_s = tl.arange(0, BS)
    dS = D * S
    plane = BC * BS

    np = tl.num_programs(0)
    pid = tl.program_id(0)
    for t in range(pid, NUMOUT // plane, np):
        m0 = t * plane
        n = m0 // (D * S)
        rem = m0 % (D * S)
        d = rem // S
        base = n * (BC * D * S) + d * S
        x2 = tl.load(x_ptr + base + offs_c[:, None] * dS + offs_s[None, :])
        mx = tl.max(x2, 0)                      # shape [BS]
        tl.store(out_ptr + m0 + offs_s, tl.log2(mx))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, D, S = x.shape
        numel = x.numel()
        out = torch.empty(numel // C, dtype=x.dtype, device=x.device)
        _maxlog2_kernel[(256,)](x, out, N, D, S, numel // C,
                                BC=C, BS=S)
        return out
