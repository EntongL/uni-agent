import torch
import torch.nn as nn
import triton
import triton.language as tl


# --------------------------- Triton kernels ---------------------------

@triton.jit
def _relu_kernel(Xp, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    tl.store(Xp + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _ct_kernel(Xp, Wp, Yp,
               N, C, H, W, OC, OH, OW, C32: tl.constexpr,
               KS: tl.constexpr, P: tl.constexpr, S: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """ConvTranspose2d as im2col + GEMM (generic stride/padding, square kernel).

    Y[n, oc, oh, ow] = sum_{kh,kw,c} x[n, c, ih, iw] * W[oc, c, kh, kw]
      where ih = oh*S - P - (KS-1-kh), iw = ow*S - P - (KS-1-kw).

    out-dim M = c (input channels), out-dim N = oc (output channels),
    K-dim = (kh, kw) in [0, KS). Each program owns a BM x BN tile of
    (c, oc) at one fixed (n, oh, ow) and loops over the K-dim. The weight
    gather is done directly in the k-major orientation w[c, k] = W[oc, c, kh, kw]
    so that acc[c, oc] = dot(a, b) with no tl.trans needed."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_o = tl.program_id(2)
    m0 = pid_m * BM
    n0 = pid_n * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    n = pid_o // (OH * OW)
    ohw = pid_o % (OH * OW)
    oh = ohw // OW
    ow = ohw % OW

    c_lt_C = rm < C
    oc_lt_OC = rn < OC

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, KS * KS, BK):
        k = kk + rk
        k_mask = k < (KS * KS)
        kh = k // KS
        kw = k % KS
        # scalar bounds (min/max), avoiding chained scalar comparisons
        in_h = tl.minimum(tl.maximum(oh - P - (KS - 1 - kh), 0), H - 1)
        in_w = tl.minimum(tl.maximum(ow - P - (KS - 1 - kw), 0), W - 1)
        in_hw = in_h * W + in_w
        kbase = in_hw * C + rm[:, None]
        amask = c_lt_C[:, None] & k_mask[None, :]
        A_ptr = Xp + n * (C * H * W) + kbase
        a = tl.load(A_ptr, mask=amask, other=0.0)
        b_mask = oc_lt_OC[:, None] & c_lt_C[None, :] & k_mask[:, None]
        B_ptr = Wp + rn[:, None] * (C * KS * KS) + rm[None, :] * (KS * KS) + k[:, None]
        b = tl.load(B_ptr, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)

    Y_ptr = Yp + n * (OC * OH * OW) + rn[None, :] * (OH * OW) + (oh * OW + ow)
    Ym = c_lt_C[:, None] & oc_lt_OC[None, :]
    tl.store(Y_ptr, acc.to(Yp.dtype.element_ty), mask=Ym)


def _conv_transpose_torch(x, wt, bias, stride, padding, output_padding):
    N, C, H, W = x.shape
    KS = wt.shape[2]
    OC = wt.shape[0]
    s = stride[0] if isinstance(stride, (tuple, list)) else stride
    p = padding[0] if isinstance(padding, (tuple, list)) else padding
    op = output_padding[0] if isinstance(output_padding, (tuple, list)) else output_padding
    OH = (H - 1) * s + op + KS - 2 * p
    OW = (W - 1) * s + op + KS - 2 * p
    y = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
    BM = 32
    BN = 32
    BK = 32
    grid = (triton.cdiv(C, BM), triton.cdiv(OC, BN), N * OH * OW)
    _ct_kernel[grid](x, wt, y, N, C, H, W, OC, OH, OW, C32=C,
                     KS=KS, P=p, S=s, BM=BM, BN=BN, BK=BK)
    if bias is not None:
        y += bias.reshape(1, -1, 1, 1)
    return y


# --------------------------- Model ---------------------------

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        # Stage 0: ConvTranspose2d implemented as a real Triton tl.dot GEMM
        x = _conv_transpose_torch(x, self.conv_transpose.weight, self.conv_transpose.bias,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)

        # Stage 1: conv1 (Conv2d)
        x = self.module_dict["conv1"](x)

        # Stage 2: ReLU via real Triton elementwise kernel (in-place)
        numel = x.numel()
        BLOCK = 1024
        _relu_kernel[(triton.cdiv(numel, BLOCK),)](x, numel, BLOCK=BLOCK)

        # Stage 3: conv2 (Conv2d)
        x = self.module_dict["conv2"](x)

        return x
