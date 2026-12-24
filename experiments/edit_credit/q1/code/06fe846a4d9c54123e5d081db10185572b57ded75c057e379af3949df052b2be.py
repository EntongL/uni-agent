import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_fwd(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, IC, OC, W, K,
    S, P, D,
    OUT_W,
    BM: tl.constexpr,
    KT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    oc = tl.program_id(1)          # out channel (scalar program id)
    pid_b = tl.program_id(2)       # batch (scalar program id)

    offs_m = pid_m * BM + tl.arange(0, BM)      # rank-1 [BM]
    offs_k = tl.arange(0, KT)                   # rank-1 [KT]
    km = offs_k < K                             # rank-1 [KT]

    acc = tl.zeros((BM,), dtype=tl.float32)
    # Conv1d weight layout OI: w[oc, k] -> flat index oc*K + k  (rank-1 [KT] vector load)
    wv = tl.load(w_ptr + oc * K + offs_k, mask=km, other=0.0).to(tl.float32)

    for k in range(K):
        # x-position vector for this tap (rank-1 [BM]); offs_m only ever meets a scalar
        xp = offs_m * S + (P - D * (K - 1)) + k * D
        xmask = (offs_m < OUT_W) & (xp >= 0) & (xp < W)
        xv = tl.load(x_ptr + pid_b * IC * W + xp, mask=xmask, other=0.0).to(tl.float32)
        # weight tap vector (rank-1 [KT]); offs_k only ever meets scalars/other rank-1 [KT]
        wtap = tl.load(w_ptr + oc * K + offs_k, mask=(offs_k == k), other=0.0).to(tl.float32)
        acc += tl.sum(xv * wtap, axis=0)        # rank-1 * rank-1 -> rank-1 -> scalar

    bval = tl.load(b_ptr + oc).to(tl.float32)   # scalar
    acc = acc + bval

    ymask = offs_m < OUT_W                      # rank-1 [BM]
    tl.store(y_ptr + pid_b * OC * OUT_W + offs_m * OC + oc, acc, mask=ymask)


def _n(v):
    """Conv1d stores stride/padding/dilation/kernel_size as tuples; normalise to int."""
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = _n(self.kernel_size)
        S = _n(self.stride)
        P = _n(self.padding)
        D = _n(self.dilation)
        OUT_W = (W + 2 * P - D * (K - 1) - 1) // S + 1

        y = torch.empty((B, OC, OUT_W), device=x.device, dtype=x.dtype)
        w = self.conv1d.weight
        b = self.conv1d.bias if self.bias else torch.zeros(OC, device=x.device, dtype=x.dtype)

        BM = 32
        KT = 1 << (K - 1).bit_length()          # next power of two >= K (for tl.arange)
        grid = (triton.cdiv(OUT_W, BM), OC, B)
        _conv1d_fwd[grid](
            x, w, b, y, B, IC, OC, W, K, S, P, D, OUT_W,
            BM=BM, KT=KT,
        )
        return y
