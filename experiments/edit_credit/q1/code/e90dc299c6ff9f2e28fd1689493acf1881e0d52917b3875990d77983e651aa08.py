import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    xv = tl.where(xv > 1.0, 1.0, xv)
    xv = tl.where(xv < -1.0, -1.0, xv)
    yv = libdevice.acos(xv)
    tl.store(y_ptr + offs, yv, mask=mask)


@triton.jit
def _convT_kernel(
    act_ptr, w_ptr, bias_ptr, out_ptr,
    B, C, H, W, K, OC, OH, OW,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    oh = offs_m // OW
    ow = offs_m - oh * OW
    out_row = b * OH + oh
    out_col = ow
    base = (b * C) * H * W
    A_ptrs = act_ptr + base + offs_m[:, None]
    W_ptrs = w_ptr + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=act_ptr.dtype.element_ty)
    for k in range(0, C * K * K, BK):
        kk = k // C
        ic = k - kk * C
        kh = kk // K
        kw = kk - kh * K
        a_off = ((ic * H + (out_row - kh)) * W + (out_col - kw))
        b_off = (ic * K + kh) * K + kw
        a_mask = ((out_row - kh) >= 0) & ((out_row - kh) < H) & \
                 ((out_col - kw) >= 0) & ((out_col - kw) < W)
        a = tl.load(A_ptrs + a_off[:, None], mask=a_mask[:, None], other=0.0)
        w = tl.load(W_ptrs + b_off[None, :])
        acc += a @ w
    bias = tl.load(bias_ptr + offs_n)
    out_ptrs = out_ptr + (b * OC + offs_n[None, :]) * (OH * OW) + offs_m[:, None]
    tl.store(out_ptrs, acc + bias[None, :])


def _as_int(v):
    if isinstance(v, (tuple, list)):
        return int(v[0])
    return int(v)


def _as_pair(v):
    if isinstance(v, (tuple, list)):
        return (int(v[0]), int(v[1]))
    return (int(v), int(v))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = _as_int(kernel_size)
        self.stride = _as_int(stride)
        self.padding = _as_pair(padding)
        self.output_padding = _as_pair(output_padding)
        self.weight = nn.Parameter(
            torch.empty(self.out_channels, in_channels, self.k, self.k)
        )
        self.bias = nn.Parameter(torch.empty(self.out_channels))
        with torch.no_grad():
            self._init_like_reference()

    def _init_like_reference(self):
        import math
        import torch.nn.init as init
        fan_in = self.in_channels * self.k * self.k
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if fan_in != 0:
            bound = 1.0 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        k = self.k
        s = self.stride
        ph, pw = self.padding
        ohp, owp = self.output_padding
        OH = (H - 1) * s - 2 * ph + ohp + k
        OW = (W - 1) * s - 2 * pw + owp + k
        OC = self.out_channels
        KK = k * k

        act = torch.empty_like(x)
        N = x.numel()
        if N > 0:
            AB = 1024
            _acos_kernel[(triton.cdiv(N, AB),)](x, act, N, BLOCK_SIZE=AB)

        # weight permute to (ic, kh, kw, oc) -> flat (C*K*K, OC)
        w2 = self.weight.permute(1, 2, 3, 0).reshape(C * KK, OC)
        bias2 = self.bias.reshape(-1)

        out = torch.empty((B, OC, OH, OW), dtype=x.dtype, device=x.device)
        BM, BN, BK = 32, 32, 1
        grid = (triton.cdiv(OH * OW, BM), triton.cdiv(OC, BN), B)
        _convT_kernel[grid](
            act, w2, bias2, out,
            B, C, H, W, k, OC, OH, OW,
            BM=BM, BN=BN, BK=BK,
        )
        return out
