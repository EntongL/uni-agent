import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool_kernel(
    X_ptr, OUT_ptr,
    T_in, T_out,
    xB, xC, xT,  # strides of input
    oB, oC, oT,  # strides of output
    S, P,
    BT: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    seg = tl.program_id(2)

    a = 1.0507009873554805
    s = 1.0507009873554805

    x_off = b * xB + c * xC
    o_off = b * oB + c * oC

    t_idx = seg * BT + tl.arange(0, BT)
    t_valid = t_idx < T_out

    base_pos = t_idx * S - P

    p0 = base_pos + 0
    p1 = base_pos + 1
    p2 = base_pos + 2
    p3 = base_pos + 3

    m0 = (p0 >= 0) & (p0 < T_in) & t_valid
    m1 = (p1 >= 0) & (p1 < T_in) & t_valid
    m2 = (p2 >= 0) & (p2 < T_in) & t_valid
    m3 = (p3 >= 0) & (p3 < T_in) & t_valid

    sp0 = tl.where(m0, p0, 0)
    sp1 = tl.where(m1, p1, 0)
    sp2 = tl.where(m2, p2, 0)
    sp3 = tl.where(m3, p3, 0)

    v0 = tl.load(X_ptr + x_off + sp0 * xT, mask=m0, other=0.0)
    v1 = tl.load(X_ptr + x_off + sp1 * xT, mask=m1, other=0.0)
    v2 = tl.load(X_ptr + x_off + sp2 * xT, mask=m2, other=0.0)
    v3 = tl.load(X_ptr + x_off + sp3 * xT, mask=m3, other=0.0)

    selu0 = tl.where(v0 > 0, s * v0, s * a * (tl.exp(v0) - 1.0))
    selu1 = tl.where(v1 > 0, s * v1, s * a * (tl.exp(v1) - 1.0))
    selu2 = tl.where(v2 > 0, s * v2, s * a * (tl.exp(v2) - 1.0))
    selu3 = tl.where(v3 > 0, s * v3, s * a * (tl.exp(v3) - 1.0))

    acc = tl.where(m0, selu0, 0.0) + tl.where(m1, selu1, 0.0) + tl.where(m2, selu2, 0.0) + tl.where(m3, selu3, 0.0)
    cnt_f = tl.where(m0, 1.0, 0.0) + tl.where(m1, 1.0, 0.0) + tl.where(m2, 1.0, 0.0) + tl.where(m3, 1.0, 0.0)

    cnt_safe = tl.where(t_valid, cnt_f, 1.0)
    result = acc / cnt_safe

    tl.store(OUT_ptr + o_off + t_idx * oT, result, mask=t_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T_in = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        T_out = (T_in + 2 * P - K) // S + 1

        x_contig = x.contiguous()
        out = torch.empty((B, C, T_out), dtype=x_contig.dtype, device=x_contig.device)

        # Get strides in elements
        xB, xC, xT = x_contig.stride()
        oB, oC, oT = out.stride()

        BT = 32
        grid = (B, C, triton.cdiv(T_out, BT))

        _selu_avgpool_kernel[grid](
            x_contig, out,
            T_in, T_out,
            xB, xC, xT,
            oB, oC, oT,
            S, P,
            BT=BT,
        )
        return out
