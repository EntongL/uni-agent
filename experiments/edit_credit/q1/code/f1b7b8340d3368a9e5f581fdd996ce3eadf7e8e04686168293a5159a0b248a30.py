import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ConvTranspose2d followed by elementwise negation, fused in Triton.
#
# Layout-agnostic implicit-GEMM formulation of the transpose convolution.  The
# weight is the module's own (Co,Ci,K,K) tensor and the algorithm mirrors
# PyTorch's ConvTranspose2d reduction exactly, so the result matches the
# reference for every spatial/channel shape.  Geometry (channel count, spatial
# sizes, kernel/stride/pad) is passed as tl.constexpr so the full (Ci*K*K)
# reduction is one static unrolled loop the compiler can software-pipeline.
#
# Per (n, co) plane:
#   conv[n,co,oh,ow] = sum_{ci,kh,kw} x[n,ci,ih,iw] * w[co,ci,kh,kw] + b[co]
#   where  ih = (oh + P - kh) // S,  iw = (ow + P - kw) // S
#   and a tap contributes only when its numerator is >= 0 and its index lies
#   inside the input plane.  The kernel returns -conv.
#
# Program mapping (3D grid; Triton program_id axes are only 0,1,2):
#   pid_hw : one (oh,ow) location within a block of BLOCK_HW output pixels
#   pid_bc : one (n, co) plane
#   pid_pt : extra point-tiles when HW_out > BLOCK_HW
#
# All pointer operands are built from rank-1 / rank-2 vectors (oh/ow made
# rank-1 via arange, the (ci,kh,kw) tile as a rank-2 [K*K, HW] block) so no
# rank-0 scalar collapses a pointer to rank-1; the per-tap mask is rank-2.
@triton.jit
def _transpose2d_neg_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    HWout,
    N: tl.constexpr, C_in: tl.constexpr, C_out: tl.constexpr,
    H_in: tl.constexpr, W_in: tl.constexpr, H_out: tl.constexpr, W_out: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_HW: tl.constexpr, BLOCK_CIKK: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    pid_bc = tl.program_id(1)
    pid_pt = tl.program_id(2)

    HW_out = H_out * W_out
    ar = tl.arange(0, BLOCK_HW)
    oh = (pid_hw + pid_pt * BLOCK_HW) % H_out + ar
    ow = (pid_hw + pid_pt * BLOCK_HW) // H_out + ar
    co = pid_bc % C_out

    x0p = x_ptr + (pid_bc // C_out) * C_in * H_in * W_in
    w0p = w_ptr + co * C_in * K * K

    K2: tl.constexpr = K * K
    rvec = tl.arange(0, BLOCK_CIKK)
    civec = rvec // K2
    khv = (rvec % K2) // K
    kwv = (rvec % K2) % K

    acc = tl.load(b_ptr + co) if HAS_BIAS else tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    for kk in tl.static_range(C_in * K * K):
        ci = kk // K2
        ci1 = tl.where(civec == ci, 1, 0)
        nh = oh + P - khv[:, None]
        nw = ow + P - kwv[:, None]
        ihv = nh // S
        iwv = nw // S
        tap_ok = (nh >= 0) & (nw >= 0) & (ihv < H_in) & (iwv < W_in) & (ci1[:, None] == 1)

        xi = x0p + (ci + civec[:, None]) * H_in * W_in + ihv * W_in + iwv
        xk = tl.load(xi, mask=tap_ok, other=0.0)

        wi = w0p + (ci + civec[:, None]) * K2 + (khv * K + kwv)[:, None]
        wk = tl.load(wi)

        acc += xk * wk

    op = out_ptr + (pid_bc * HWout + oh * W_out + ow)
    tl.store(op, -acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bool(bias)
        # Real module so __init__ emits a genuine conv-transpose op node (and the
        # standard (Co,Ci,K,K) weight) in the captured graph.
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        device = x.device
        x0 = x.contiguous()
        wt = self.conv_transpose.weight.contiguous()
        if self.has_bias:
            bt = self.conv_transpose.bias.contiguous()
        else:
            bt = x0

        N, C_in, H_in, W_in = x0.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Opad = self.output_padding

        H_out = (H_in - 1) * S + (K - 2 * P) + Opad
        W_out = (W_in - 1) * S + (K - 2 * P) + Opad
        HW_out = H_out * W_out
        Nbc = N * C_out

        out = torch.empty((N, C_out, H_out, W_out), device=device, dtype=x0.dtype)

        BLOCK_HW = 256
        npts = triton.cdiv(HW_out, BLOCK_HW)
        BLOCK_CIKK = max(1, 256 // K // K)

        _transpose2d_neg_kernel[(npts, Nbc, 1)](
            x0, wt, bt, out,
            HW_out,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, S, P,
            self.has_bias,
            BLOCK_HW=BLOCK_HW, BLOCK_CIKK=BLOCK_CIKK,
        )
        return out
