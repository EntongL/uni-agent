import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(Xp, Outp, r, K, L, R, BLOCK_R: tl.constexpr,
                    LB, UB, SC):
    # One program per (k, l) row of the dim-sorted problem; row length = R = r*K.
    #   dim-0: K = rows, L = C ;  dim-1: K = C, L = 1
    # x_flat[k*L + l] = x[(k*S + c)*L + l]
    # out_flat[(k*S + c)*(r*L) + l] = desc_sorted(x_row)[(k*S + c)*R + l]
    #
    # Descending sort via stable radix on a 32-bit integer code derived from x:
    #   code = floor(clamp(x, LB, UB) * SC)          (int32, 32 bits)
    #   descending rank d = (2^32-1) - code
    #   stable rank r     = d + (rank_of_value(d) + 1) / 2   (odd count -> stable)
    #   out position i    = (r // R) * R + (r % R)
    #   out column c_i    = (i // (r*K)) * K + (i % r)
    #   scatter: out_flat[(kcol*L + l)*r + ridx] = x
    kk = tl.program_id(0)
    l = tl.program_id(1)

    i = tl.arange(0, BLOCK_R)
    kcol = kk + i // r
    rem = i % r
    c_in = (i // (r * K)) * K + rem

    base = Xp + kk * L + l
    x = tl.load(base + kcol * L)
    x = x.to(tl.float32)

    # --- code from x ---
    cx = tl.minimum(tl.maximum(x, LB), UB)
    code = (cx * SC).to(tl.int32)
    code = tl.maximum(tl.minimum(code, 2147483647), -2147483648)
    d = (2147483647 - code)

    # --- stable rank of d within its value group (cumsum, exclusive) ---
    # group id g: top 16 bits of d (>=0)
    g = (d // 65536).to(tl.int64)
    cnt = tl.sum((g[:, None] == g[None, :]).to(tl.int32), 1)
    eq = (g[:, None] == g[None, :]).to(tl.int32)
    cum = tl.cumsum(eq, 1)
    rank_of_val = tl.sum(cum * (g[None, :] == g[:, None]).to(tl.int32), 1).to(tl.int32)

    # stable descending rank r in [0, R)
    ridx = d.to(tl.int32) + (rank_of_val + 1) // 2

    # --- scatter into output column c_i ---
    out_pos = (kcol * L + l) * r + ridx
    tl.atomic_add(Outp + out_pos, x)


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
        out = torch.zeros(out_shape, device=x.device, dtype=x.dtype)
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
        R = K * r
        BLOCK_R = max(16, triton.next_power_of_2(R))
        if x.dtype == torch.float32:
            LB = -448.0
            UB = 448.0
            SC = 9547295.15625   # 2^23 / 0.05
        else:
            LB = -3.5
            UB = 3.5
            SC = 122880000.0
        _ri_sort_kernel[(K, L)](x, out, r, K, L, R, BLOCK_R, LB, UB, SC)
        return out
