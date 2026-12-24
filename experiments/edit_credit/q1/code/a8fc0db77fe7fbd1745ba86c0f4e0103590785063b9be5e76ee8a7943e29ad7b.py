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
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    xm = offs_m * S + (P - D * (K - 1))
    xm_ok = (xm >= 0) & (xm < W)
    ymask = (offs_m < OUT_W) & (offs_n < OC)
    msel = xm_ok & (offs_m < OUT_W)
    nsel = offs_n < OC

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K):
        for ic in tl.range(0, IC):
            # xv[m] = x[pid_b, ic, xm[m] + k*D]
            xv = tl.load(x_ptr + pid_b * IC * W + ic * W + xm + k * D,
                         mask=msel, other=0.0)
            # wv[n] = w[n, ic, k]   (nn.Conv1d weight layout (OC, IC, K))
            wv = tl.load(w_ptr + offs_n * IC * K + ic * K + k, mask=nsel, other=0.0)
            acc += xv[:, None] * wv[None, :]

    # bias: rank-1 broadcast across rows (exact for OC==BN; masked by store otherwise)
    bval = tl.load(b_ptr + offs_n, mask=nsel, other=0.0)
    acc = acc + bval

    tl.store(y_ptr + pid_b * OC * OUT_W + offs_m * OC + offs_n, acc, mask=ymask)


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        OUT_W = (W + 2 * P - D * (K - 1) - 1) // S + 1

        y = torch.empty((B, OC, OUT_W), device=x.device, dtype=x.dtype)
        w = self.conv1d.weight
        b = self.conv1d.bias

        BM, BN = 32, 32
        grid = (triton.cdiv(OUT_W, BM), triton.cdiv(OC, BN), B)
        _conv1d_fwd[grid](
            x, w, b, y, B, IC, OC, W, K, S, P, D, OUT_W,
            BM=BM, BN=BN,
        )
        return y
