import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(Xp, Outp, r, S, K, L, BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    # Each program handles one independent (k, l) row of the dim-sorted problem.
    #   dim-0:  K = rows, L = C  (row stride S = L, base = k*L)
    #   dim-1:  K = C,   L = 1   (row stride S = 1, base = k)
    # torch.sort(dim) default is descending, so we reverse the ascending tl.sort row.
    kk = tl.program_id(0)
    ll = tl.program_id(1)
    base = Xp + kk * S + ll
    i = tl.arange(0, BLOCK_K)
    # interleave input column index: i -> (kcol, src_j)
    kcol = kk + i // r
    rem = i % r
    src_j = (i // (r * K)) * K + rem
    val = tl.load(base + kcol * S + src_j * L)
    val = val.to(tl.float32)
    svals = tl.flip(tl.sort(val))
    # output column index: i -> (kcol_o, src_j_o)
    kcol_o = kk + i // r
    src_j_o = (i // (r * K)) * K + (i % r)
    op = Outp + (kcol_o * S + src_j_o * L) + ll
    tl.store(op, svals.to(Outp.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        r = self.repeat_interleave_repeats
        dim = self.sort_dim
        out_shape = list(x.shape)
        out_shape[dim] = out_shape[dim] * r
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n = x.numel()
        if nd >= 2:
            if dim == 0:
                K = x.shape[0]
                L = n // K
            elif dim == nd - 1:
                K = x.shape[-1]
                L = 1
            else:
                K = x.shape[dim]
                L = 1
                for d in range(dim + 1, nd):
                    L *= x.shape[d]
        else:
            K = x.shape[0]
            L = 1
        S = L
        BLOCK_K = max(16, triton.next_power_of_2(K * r))
        BLOCK_L = max(16, triton.next_power_of_2(L))
        _ri_sort_kernel[(K, L)](x, out, r, S, K, L, BLOCK_K, BLOCK_L)
        return out
