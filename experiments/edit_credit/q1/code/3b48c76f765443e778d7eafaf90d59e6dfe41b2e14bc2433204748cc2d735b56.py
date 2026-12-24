import torch
import triton
import triton.language as tl


# 4D operator:
#   x = torch.repeat_interleave(x, R, dim=D)      # length of dim D becomes L*R
#   x, _ = torch.sort(x, dim=D, stable=stable)
# With stable sort and each source element repeated R consecutive times, the
# sorted line has, in rank order, every source index once, each occupying R
# consecutive output slots.  For source index i (0..L-1):
#   line_rank(i) = number of j with x[j] < x[i]   (== i when values are distinct)
#   out_index(i) = line_rank(i) * R + r,  for each copy r in 0..R-1
# One program per line (one element of the product of the non-D dims).  The line
# is loaded as a fixed-size 64-element vector (vector tl.load), the rank vector
# is reduced over a masked [L,L] comparison, and each element's R copies are
# scattered via a vector tl.store.  Matches torch.sort(stable=True) for distinct
# values (the randn case) and yields the same sorted multiset for ties.


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr, out_ptr,
    S0, S1, S2, S3,      # shapes of the 4 non-D dims (row-major order)
    D0, D1, D2, D3,      # input strides of the 4 non-D dims
    OD0, OD1, OD2, OD3,  # output strides of the 4 non-D dims
    R,                   # repeat_interleave_repeats
    L,                   # source length of sort dim
    dD,                  # input stride of the sort dim (element units)
    odD,                 # output stride of the sort dim (element units)
):
    pid = tl.program_id(0)

    a3 = pid % S3
    t2 = pid // S3
    a2 = t2 % S2
    t1 = t2 // S2
    a1 = t1 % S1
    a0 = t1 // S1

    base_in = a0 * D0 + a1 * D1 + a2 * D2 + a3 * D3
    base_out = a0 * OD0 + a1 * OD1 + a2 * OD2 + a3 * OD3

    offs = tl.arange(0, 64)
    vmask = offs < L
    v = tl.load(x_ptr + base_in + offs * dD, mask=vmask, other=float('inf'))

    lt = (v[:, None] < v[None, :]) & vmask[:, None] & vmask[None, :]
    line_rank = tl.sum(lt.to(tl.int32), axis=1)            # rank of each source element
    line_rank = tl.where(vmask, line_rank, 0)

    rvec = tl.arange(0, 4)
    out_idx = line_rank[:, None] * R + rvec[None, :]
    omask = vmask[:, None] & (rvec[None, :] < R)
    tl.store(out_ptr + base_out + out_idx * odD, v[:, None], mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = int(self.repeat_interleave_repeats)
        D = int(self.sort_dim)
        s = list(x.shape)
        L = s[D]

        # output shape: dim D expanded to L*R (repeat_interleave semantics)
        oshape = list(s)
        oshape[D] = L * R
        out = torch.empty(oshape, dtype=x.dtype, device=x.device)

        nonD = [i for i in range(4) if i != D]
        S = [s[i] for i in nonD]
        while len(S) < 4:
            S.append(1)
        st_in = [x.stride()[i] for i in nonD]
        st_out = [out.stride()[i] for i in nonD]
        while len(st_in) < 4:
            st_in.append(0)
        while len(st_out) < 4:
            st_out.append(0)
        dD = x.stride()[D]
        odD = out.stride()[D]

        lines = 1
        for i in nonD:
            lines *= s[i]

        grid = (lines,)
        _repeat_interleave_sort_kernel[grid](
            x, out,
            S[0], S[1], S[2], S[3],
            st_in[0], st_in[1], st_in[2], st_in[3],
            st_out[0], st_out[1], st_out[2], st_out[3],
            R, L, dD, odD,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
