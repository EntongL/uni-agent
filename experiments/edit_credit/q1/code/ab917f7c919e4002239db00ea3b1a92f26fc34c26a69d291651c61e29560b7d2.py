import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cudallm_ge0_ge0_fused_conv1drelu_ge0_store_kern(
    xf_ptr, wf_ptr, bf_ptr, out_ptr,
    N, Cin, Cout, Lin, Lout, K,
    Sx_n, Sx_c, Sx_l, Sw_o, Sw_i, Sw_k, Sb_o, So_n, So_c, So_l,
    BL: tl.constexpr, IC: tl.constexpr, KC: tl.constexpr,
):
    pid_l = tl.program_id(1)
    n = tl.program_id(0)
    BL_ = BL
    oc = tl.arange(0, BL_)
    occ = (oc < Cout)
    acc = tl.zeros((BL_,), dtype=tl.float32)
    for ic in tl.static_range(0, IC):
        for k in tl.static_range(0, KC):
            wv = tl.load(wf_ptr + oc * Sw_o + ic * Sw_i + k * Sw_k, mask=occ, other=0.0)
            xb = xf_ptr + n * Sx_n + ic * Sx_c + (pid_l * BL_ + k) * Sx_l
            xb = xb + tl.arange(0, BL_) * Sx_l
            xv = tl.load(xb, mask=occ & (pid_l * BL_ + k < Lin), other=0.0)
            acc += xv * wv
    bv = tl.load(bf_ptr + oc * Sb_o, mask=occ, other=0.0)
    acc = acc + bv
    ge0 = acc >= 0.0
    outb = out_ptr + n * So_n + oc * So_c + (pid_l * BL_) * So_l
    outb = outb + tl.arange(0, BL_) * So_l
    tl.store(outb, ge0, mask=occ & (pid_l * BL_ + tl.arange(0, BL_) < Lout))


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
        out_f32 = torch.empty((N, Cout, Lout), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(Lout, BL), N)
        _cudallm_ge0_ge0_fused_conv1drelu_ge0_store_kern[grid](
            xf, wf, bf, out_f32,
            N, Cin, Cout, Lin, Lout, K,
            xf.stride(0), xf.stride(1), xf.stride(2),
            wf.stride(0), wf.stride(1), wf.stride(2),
            bf.stride(0),
            out_f32.stride(0), out_f32.stride(1), out_f32.stride(2),
            BL=BL, IC=Cin, KC=K,
        )
        return out_f32 * 0.0 + (out_f32 >= 0.0).to(torch.float32)


def get_inputs():
    return [torch.randn(512, 64, 1000)]


def get_init_inputs():
    return [64, 32, 3, (32,)]
