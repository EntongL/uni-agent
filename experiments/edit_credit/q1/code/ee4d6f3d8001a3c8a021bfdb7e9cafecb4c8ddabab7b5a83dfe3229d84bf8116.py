import torch
import triton
import triton.language as tl


@triton.jit
def _knn_scan_kernel(x_ptr, o_ptr,
                     M, S, L,
                     MB: tl.constexpr, SB: tl.constexpr, LB: tl.constexpr):
    """Reference operator with dim == 1, any ndim, last dim L.

        y = cumsum(x, 1) + stack(meshgrid(arange(shape[2:]), indexing="ij"), 0)
    For any valid [B,C,S1,...] input this equals cumsum(x,1) + (last-axis index):
        out[m,s,l] = (sum_{s'<=s} x[m,s',l]) + l
    where m flattens leading axes, s is the reduction axis, l is the last axis.
    x/o are contiguous with last two axes (S, L) and leading size M; the linear
    element index of (m,s,l) is ((m*S + s)*L + l).
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_m = pid_m * MB + tl.arange(0, MB)
    offs_s = pid_s * SB + tl.arange(0, SB)
    offs_l = pid_l * LB + tl.arange(0, LB)

    mask_m = offs_m < M
    mask_s = offs_s < S
    mask_l = offs_l < L

    m3 = offs_m[:, None, None]
    s3 = offs_s[None, :, None]
    l3 = offs_l[None, None, :]

    off3 = (m3 * S + s3) * L + l3
    omask_o = mask_m[:, None, None] & mask_s[None, :, None] & mask_l[None, None, :]

    acc = tl.zeros((MB, SB, LB), dtype=x_ptr.dtype.element_ty)
    for sc in range(0, S):
        oc = sc + tl.arange(0, SB)
        omask = (oc >= sc) & mask_s
        offs_x = (m3 * S + oc[None, :, None]) * L + l3
        xmask = mask_m[:, None, None] & omask[None, :, None] & mask_l[None, None, :]
        xtile = tl.load(x_ptr + offs_x, mask=xmask, other=0.0)
        acc += xtile
        out = acc + l3.to(acc.dtype)
        tl.store(o_ptr + off3, out, mask=omask_o)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Reference operator for this episode: cumsum along dim 1, then add the
        # stacked ij meshgrid of arange over the trailing spatial dims, which for
        # any valid [B,C,S1,...] input reduces to adding the last-axis index.
        L = x.shape[-1]
        S = x.shape[1]
        M = x.numel() // (S * L)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        MB = 16
        SB = 16
        LB = max(1, min(16, triton.next_power_of_2(L)))
        grid = (triton.cdiv(M, MB), triton.cdiv(S, SB), triton.cdiv(L, LB))
        _knn_scan_kernel[grid](xc, out, M, S, L,
                               MB=MB, SB=SB, LB=LB)
        return out
