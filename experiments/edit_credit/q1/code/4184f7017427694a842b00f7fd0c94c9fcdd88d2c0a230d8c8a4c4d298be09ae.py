import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(Xp, Outp, r, S, K, L, BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    # One program per independent (k, l) row of the dim-sorted problem.
    #   dim-0: K = rows, L = C, S = L ;   dim-1: K = C, L = 1, S = 1
    # In-row column c (0..L-1):
    #   input  flat: (k*S + c) * L + l            (l = program_id(1))
    #   output flat: (k*S + c) * (r*L) + l        (l = program_id(1))
    # torch.sort(dim) default is descending -> reverse the ascending tl.sort row.
    kk = tl.program_id(0)
    l = tl.program_id(1)
    i = tl.arange(0, BLOCK_K)

    # input column index: interleave order i -> (kcol, c)
    kcol = kk + i // r
    rem = i % r
    c_in = (i // (r * K)) * K + rem

    # output column index: sorted order i -> (kcol_o, c_out)
    kcol_o = kk + i // r
    c_out = (i // (r * K)) * K + (i % r)

    src = (kk * S + c_in) * L + l
    val = tl.load(Xp + src)
    val = val.to(tl.float32)
    svals = tl.flip(tl.sort(val))
    dst = (kcol_o * S + c_out) * (r * L) + l
    tl.store(Outp + dst, svals.to(Outp.dtype.element_ty))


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
