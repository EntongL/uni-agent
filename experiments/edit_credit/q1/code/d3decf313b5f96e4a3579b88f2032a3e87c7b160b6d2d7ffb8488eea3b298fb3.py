import torch
import triton
import triton.language as tl


# 4D operator:
#   x = torch.repeat_interleave(x, R, dim=D)      # length of dim D becomes L*R
#   x, _ = torch.sort(x, dim=D, stable=stable)
# With stable sort and each source element repeated R consecutive times, the
# sorted line has, in rank order, every source index once, each occupying R
# consecutive output slots.  For output index j on the repeated dim:
#   src = j // R          (which source element, 0..L-1)
#   off = j % R           (which copy within the run, 0..R-1)
#   line_rank = number of source indices strictly less than src  (== src when values are distinct)
#   out_index = line_rank * R + off
# The kernel loads the L source values per line, computes the line_rank of every
# source element via pairwise comparisons (matching the stable sort of a permuted
# distinct-value line), and scatters each element to its out_index.
# The non-D dims are passed as a single flat tuple (shape+strides, row-major) and
# decomposed uniformly so a single pid -> line-base mapping works for any D.


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr, out_ptr,
    S0, S1, S2, S3,      # shapes of the 4 non-D dims (row-major order)
    D0, D1, D2, D3,      # strides of the 4 non-D dims (row-major order)
    R,                   # repeat_interleave_repeats
    L,                   # source length of sort dim
    dD,                  # stride of the sort dim (element units)
):
    pid = tl.program_id(0)

    a3 = pid % S3
    t2 = pid // S3
    a2 = t2 % S2
    t1 = t2 // S2
    a1 = t1 % S1
    a0 = t1 // S1

    base = a0 * D0 + a1 * D1 + a2 * D2 + a3 * D3

    offs = tl.arange(0, 64)
    src = tl.load(x_ptr + base + offs * dD)
    valid = offs < L
    src_safe = tl.where(valid, src, float('inf'))

    lt = (src_safe[:, None] < src_safe[None, :]) & (offs[:, None] < L) & (offs[None, :] < L)
    line_rank = tl.sum(lt.to(tl.int32), axis=1)          # rank of each source element
    src_rank = tl.where(valid, line_rank, 0)

    out_index = src_rank * R + (offs // L)

    obase = base + out_index * dD
    tl.store(out_ptr + obase, src, mask=valid)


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
        out = torch.empty_like(x)

        nonD = [i for i in range(4) if i != D]
        S = [s[i] for i in nonD]
        while len(S) < 4:
            S.append(1)
        st = [x.stride()[i] for i in nonD]
        while len(st) < 4:
            st.append(0)
        dD = x.stride()[D]

        lines = 1
        for i in nonD:
            lines *= s[i]

        if L > 64:
            return torch.sort(torch.repeat_interleave(x, R, dim=D), dim=D, stable=self.sort_stable)[0]

        grid = (lines,)
        _repeat_interleave_sort_kernel[grid](
            x, out,
            S[0], S[1], S[2], S[3],
            st[0], st[1], st[2], st[3],
            R, L, dD,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
