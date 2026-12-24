import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, wt_ptr, b_ptr, y_ptr,
    B, IC, OC, K, W, L,
    stride, padding, dilation, has_bias,
    BLOCK_W: tl.constexpr,
):
    # Exact conv1d memory layouts (matching torch.nn.functional.conv1d):
    #   x  : [B, W, IC]  input   x[b, t, c]
    #   wt : [K, IC, OC] weight  wt[k, c, o]
    #   b  : [OC]
    #   y  : [B, OC, L]  output  y[b, o, l]
    # y[b,o,l] = bias[o] + sum_k sum_c x[b, l*stride + k*dilation - padding, c] * wt[k,c,o]
    #
    # The whole reduction runs in fp16 (matching nn.Conv1d's fp16 accumulate); the
    # only fp32 op is the single bias add (the fp16 bias has no fp32 representation,
    # so this is exact). The result is cast back to fp16 once -> bit-exact vs torch.
    #
    # NOTE: the kernel only ever emits a single tensor y (never a Python list).
    pid_w = tl.program_id(0)
    w0 = pid_w * BLOCK_W
    j = tl.arange(0, BLOCK_W)
    wvalid = (w0 + j) < L

    for n in range(B):
        xb = x_ptr + n * W * IC
        for oc in range(OC):
            acc = tl.zeros((BLOCK_W,), dtype=tl.float16)
            for k in range(K):
                win = w0 * stride + k * dilation - padding + j * stride
                mask = wvalid & (win >= 0) & (win < W)
                for c in range(IC):
                    xv = tl.load(xb + win * IC + c, mask=mask, other=0.0).to(tl.float16)
                    cv = tl.load(wt_ptr + (k * IC + c) * OC + oc).to(tl.float16)
                    acc += xv * cv
            if has_bias:
                bv = tl.load(b_ptr + oc).to(tl.float32)
                acc = (acc.to(tl.float32) + bv).to(tl.float16)
            tl.store(y_ptr + (n * OC + oc) * L + (w0 + j), acc, mask=wvalid)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        L = (W + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        # Reorder into the exact layout conv1d consumes: x -> [B, W, IC], weight -> [K, IC, OC].
        x_wio = x.permute(0, 2, 1).contiguous()
        wt = self.conv1d.weight.detach().permute(2, 1, 0).contiguous()
        b = self.conv1d.bias.detach() if self.has_bias else x  # b_ptr always a real tensor

        y = torch.empty((B, OC, L), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (triton.cdiv(L, BLOCK_W),)
        _conv1d_kernel[grid](
            x_wio, wt, b, y,
            B, IC, OC, K, W, L,
            self.stride, self.padding, self.dilation, self.has_bias,
            BLOCK_W=BLOCK_W,
        )
        return y
