import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_im2col_dot_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    IC, H, W,
    SH, SW, PH, PW, DH, DW,
    HOUT, WOUT,
    OC,
    IC_C: tl.constexpr, KH_C: tl.constexpr, KW_C: tl.constexpr,
    KHW_C: tl.constexpr,          # IC_C * KH_C * KW_C (logical im2col K)
    K_BLOCK: tl.constexpr,        # padded power-of-two K for tl.dot
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    # ---- M dimension: spatial output positions (oh,ow) for one batch element ----
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offsets < HOUT * WOUT
    oh = m_offsets // WOUT
    ow = m_offsets % WOUT

    # ---- N dimension: output channels ----
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < OC

    # ---- K dimension: im2col index k = ic*KHW_spatial + ii*KW_C + jj, KHW_spatial=KH_C*KW_C ----
    k_idx = tl.arange(0, K_BLOCK)
    k_valid = k_idx < KHW_C
    # decompose k -> (ic, ii, jj)
    KHKW_C: tl.constexpr = KH_C * KW_C          # spatial tap count per ic
    ic = k_idx // KHKW_C
    r = k_idx % KHKW_C
    ii = r // KW_C
    jj = r % KW_C

    # input spatial source coords for each (m, k)
    xh = oh[:, None] * SH - PH + ii[None, :] * DH
    xw = ow[:, None] * SW - PW + jj[None, :] * DW
    b_in = pid_b
    in_base = b_in * IC_C * H * W

    a_mask = (
        (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)
        & k_valid[None, :] & m_mask[:, None]
    )
    # x layout [B, IC, H, W]; addr = base + ic*H*W + xh*W + xw
    a_addr = in_base + ic[None, :] * (H * W) + xh * W + xw
    a = tl.load(x_ptr + a_addr, mask=a_mask, other=0.0).to(tl.float32)   # [BLOCK_M, K_BLOCK]

    # B matrix: B[k, n] = w[n, ic, ii, jj] = w_flat[n*KHW_C + k]
    # weight layout [OC, IC, KH, KW], flat index = ((oc*IC + ic)*KH + ii)*KW + jj = oc*KHW_C + ic*KHKW...
    # careful: oc*KHW_C + (ic*KHKW_C + ii*KW_C + jj) ; and k = ic*KHKW_C + ii*KW_C + jj  =>  flat = oc*KHW_C + k
    b_addr = n_offsets[None, :] * KHW_C + k_idx[:, None]
    b_mask = k_valid[:, None] & n_mask[None, :]
    bmat = tl.load(w_ptr + b_addr, mask=b_mask, other=0.0).to(tl.float32)  # [K_BLOCK, BLOCK_N]

    acc = tl.dot(a, bmat, input_precision="ieee")  # [BLOCK_M, BLOCK_N] fp32 accumulate

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + n_offsets, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias_val[None, :]

    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    out_off = ((b_in * OC + n_offsets[None, :]) * HOUT + oh[:, None]) * WOUT + ow[:, None]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        st = stride if isinstance(stride, tuple) else (stride, stride)
        pd = padding if isinstance(padding, tuple) else (padding, padding)
        dl = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.kernel_size = ks
        self.stride = st
        self.padding = pd
        self.dilation = dl
        self.has_bias = bias

    def forward(self, x):
        B, IC, H, W = x.shape
        OC = self.out_channels
        KH, KW = self.kernel_size
        SH, SW = self.stride
        PH, PW = self.padding
        DH, DW = self.dilation

        HOUT = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        WOUT = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        out = torch.empty((B, OC, HOUT, WOUT), device=x.device, dtype=x.dtype)

        KHW = IC * KH * KW
        # padded power-of-two K for tl.dot, at least 16
        K_BLOCK = 16
        while K_BLOCK < KHW:
            K_BLOCK *= 2

        BLOCK_M = 64
        BLOCK_N = 32

        spatial = HOUT * WOUT
        grid_b = B
        grid_m = triton.cdiv(spatial, BLOCK_M)
        grid_n = triton.cdiv(OC, BLOCK_N)

        w = self.conv2d.weight
        b = self.conv2d.bias if self.has_bias else w

        _conv2d_im2col_dot_kernel[(grid_b, grid_m, grid_n)](
            x, w, b, out,
            IC, H, W,
            SH, SW, PH, PW, DH, DW,
            HOUT, WOUT,
            OC,
            IC_C=IC, KH_C=KH, KW_C=KW,
            KHW_C=KHW,
            K_BLOCK=K_BLOCK,
            HAS_BIAS=self.has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
width = 256
height = 256
stride = 1
padding = (1, 2)
dilation = (1, 1)
bias = True


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]
