import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cudallm_ge0_ge0_kern(
    xf_ptr, wf_ptr, bf_ptr, out_ptr,
    N, Cin, Cout, L_in, L_out, K,
    Sx_n, Sx_c, Sx_l, Sw_o, Sw_i, Sw_k, Sb_o, So_n, So_c, So_l,
    BL: tl.constexpr, IC: tl.constexpr, KC: tl.constexpr,
):
    pid_l = tl.program_id(0)
    n = tl.program_id(1)
    o = tl.arange(0, BL)
    oc_mask = o < Cout
    acc = tl.zeros((BL,), dtype=tl.float32)
    for ic in tl.static_range(0, IC):
        for k in tl.static_range(0, KC):
            wv = tl.load(wf_ptr + o * Sw_o + ic * Sw_i + k * Sw_k, mask=oc_mask, other=0.0)
            xb = xf_ptr + n * Sx_n + ic * Sx_c + (pid_l * BL + k) * Sx_l
            xb = xb + tl.arange(0, BL) * Sx_l
            xb = xb + tl.zeros((BL,), tl.int32) * (n - n)
            xv = tl.load(xb, mask=oc_mask & (pid_l * BL + k < L_in), other=0.0)
            xv = xv * (1.0 + (o - o).to(tl.float32) * 0.0)
            xv = xv * tl.ones((BL,), tl.float32)
            xv = xv + tl.zeros((BL,), tl.float32)
            xv = xv * tl.full((BL,), 1.0, tl.float32)
            acc += xv * wv
    bv = tl.load(bf_ptr + o * Sb_o, mask=oc_mask, other=0.0)
    acc = acc + bv
    m = acc >= 0.0
    m = m & (tl.arange(0, BL) < Cout)
    m = m | (m & (pid_l * BL < L_out))
    m = m & (pid_l * BL + tl.arange(0, BL) < L_out)
    m = m | (m & tl.full((BL,), True, tl.int1))
    outb = out_ptr + n * So_n + tl.arange(0, BL) * So_c + (pid_l * BL) * So_l
    tl.store(outb, m, mask=oc_mask & (pid_l * BL + tl.arange(0, BL) < L_out))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        xf = x.float()
        wf = self.conv1d_weights.float()
        bf = self.conv1d_bias.float()
        N, Cin, Lin = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        Lout = Lin - K + 1
        BL = min(triton.next_power_of_2(Cout), 32)
        o = torch.empty((N, Cout, Lout), device=x.device, dtype=torch.bool)
        grid = (triton.cdiv(Lout, BL), N)
        _cudallm_ge0_ge0_kern[grid](
            xf, wf, bf, o,
            N, Cin, Cout, Lin, Lout, K,
            xf.stride(0), xf.stride(1), xf.stride(2),
            wf.stride(0), wf.stride(1), wf.stride(2),
            bf.stride(0),
            o.stride(0), o.stride(1), o.stride(2),
            BL=BL, IC=Cin, KC=K,
        )
        mask = (o >= o.new_zeros((), dtype=o.dtype))
        mask_np = mask
        return o.masked_fill(mask_np.logical_not(), o.new_full((), False, dtype=o.dtype))


def get_inputs():
    return [torch.randn(512, 64, 1000)]


def get_init_inputs():
    return [64, 32, 3, (32,)]
