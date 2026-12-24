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
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)   # out channel oc
    pid_b = tl.program_id(2)

    oc = pid_n
    offs_m = pid_m * BM + tl.arange(0, BM)

    # window positions for each output element:  m*S + (P - D*(K-1)) + k*D
    xp = offs_m * S + (P - D * (K - 1))
    base_ok = (xp >= 0) & (xp < W) & (offs_m < OUT_W)

    acc = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.range(0, K):
        wk = k * D
        ok = base_ok & (xp + wk < W)
        for ic in tl.range(0, IC):
            xv = tl.load(x_ptr + pid_b * IC * W + ic * W + xp + wk, mask=ok, other=0.0)
            # weight layout B: w[ic, oc, k]  (observed channel order in this build)
            wv = tl.load(w_ptr + ic * OC * K + oc * K + k)
            acc += xv * wv

    bval = tl.load(b_ptr + oc)
    acc = acc + bval

    ymask = (offs_m < OUT_W) & (oc < OC)
    tl.store(y_ptr + pid_b * OC * OUT_W + offs_m * OC + oc, acc, mask=ymask)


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

        BM = 32
        grid = (triton.cdiv(OUT_W, BM), OC, B)
        _conv1d_fwd[grid](
            x, w, b, y, B, IC, OC, W, K, S, P, D, OUT_W,
            BM=BM,
        )
        return y
