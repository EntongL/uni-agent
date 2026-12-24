import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_bitonic_kernel(X, OUT_VAL, OUT_IDX, N,
                            stride_xm, stride_xn,
                            stride_vm, stride_vn,
                            stride_im, stride_in,
                            N2: tl.constexpr):
    # One program per element.  The row (N elements) is bitonic-sorted
    # entirely in scalar registers: every (i, j, k) compare-exchange is
    # guarded by `if lane == i` / `if lane == (i ^ j)`, so `v`/`o` stay
    # scalars and the code compiles on the BiSheng backend (vectorized
    # tl.sort's radix path does not).  `o` tracks the original column index
    # of the value held by this lane, giving torch.sort's argmin indices.
    row = tl.program_id(0)
    lane = tl.program_id(1)

    v = tl.erf(tl.load(X + row * stride_xm + lane * stride_xn))
    o = lane.to(tl.int32)

    for i in tl.static_range(0, N2):
        for j in tl.static_range(1, N2, 2):
            for k in tl.static_range(0, j, 2):
                if ((i & k) == 0):
                    if lane == i:
                        q = i ^ j
                        vv = tl.load(OUT_VAL + row * stride_vm + q * stride_vn)
                        oo = tl.load(OUT_IDX + row * stride_im + q * stride_in)
                        if (v > vv) or ((v == vv) and (o > oo)):
                            v = vv
                            o = oo
                    elif lane == (i ^ j):
                        p = i
                        vv = tl.load(OUT_VAL + row * stride_vm + p * stride_vn)
                        oo = tl.load(OUT_IDX + row * stride_im + p * stride_in)
                        if (v < vv) or ((v == vv) and (o < oo)):
                            v = vv
                            o = oo

    tl.store(OUT_VAL + row * stride_vm + lane * stride_vn, v)
    tl.store(OUT_IDX + row * stride_im + lane * stride_in, o)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        out_val = torch.empty_like(x)
        out_idx = torch.empty(x.shape, device=x.device, dtype=torch.int32)
        N2 = triton.next_power_of_2(N)
        grid = (rows, N)
        _erf_sort_bitonic_kernel[grid](
            x, out_val, out_idx, N,
            x.stride(0), x.stride(1),
            out_val.stride(0), out_val.stride(1),
            out_idx.stride(0), out_idx.stride(1),
            N2=N2,
        )
        return out_val, out_idx
