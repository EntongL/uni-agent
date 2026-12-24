import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,          # (N, C, W) fp32
    w_ptr,          # (OC, C, K) fp32
    b_ptr,          # (OC,) fp32 (bias, may be unused)
    out_ptr,        # (N, OC, Wout) fp32
    N, C, W, OC, K, Wout,
    stride, padding, dilation,
    HAS_BIAS,
    BLOCK_T: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_oc = tl.program_id(2)

    t0 = pid_t * BLOCK_T
    oc0 = pid_oc * BLOCK_OC

    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_oc = oc0 + tl.arange(0, BLOCK_OC)
    t_mask = offs_t < Wout

    # per-position input index base: src_i = t*stride + i*dilation - padding
    t_base = offs_t * stride - padding  # shape (BLOCK_T,)

    # acc shape (BLOCK_T, BLOCK_OC)
    acc = tl.zeros((BLOCK_T, BLOCK_OC), dtype=tl.float32)

    for i in tl.static_range(K):
        src = t_base + i * dilation  # (BLOCK_T,)
        x_valid = (src >= 0) & (src < W)
        src_c = tl.where(x_valid, src, 0)
        # gather x[n, cin, src] for all cin
        for cin in tl.static_range(C):
            xv = tl.load(x_ptr + pid_n * (C * W) + cin * W + src_c)  # (BLOCK_T,)
            wv = tl.load(w_ptr + offs_oc * (C * K) + cin * K + i)   # (BLOCK_OC,)
            xv = tl.where(x_valid, xv, 0.0)
            acc += xv[:, None] * wv[None, :]

    if HAS_BIAS:
        b = tl.load(b_ptr + offs_oc)  # (BLOCK_OC,)
        acc += b[None, :]

    out_offs = (pid_n * (OC * Wout) + offs_oc[None, :] * Wout + offs_t[:, None])
    tl.store(out_ptr + out_offs, acc, mask=t_mask[:, None])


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv1d
        weight = conv.weight.detach()
        bias = conv.bias.detach()
        Cin = weight.shape[1]
        OC = weight.shape[0]
        K = weight.shape[2]
        stride = conv.stride[0]
        padding = conv.padding[0]
        dilation = conv.dilation[0]
        N, C, W = x.shape
        Wout = (W + 2 * padding - K * dilation - (dilation - 1)) // stride + 1

        x = x.contiguous()
        weight = weight.contiguous()

        out = torch.empty((N, OC, Wout), device=x.device, dtype=x.dtype)

        BLOCK_T = 16
        BLOCK_OC = 8

        grid = (
            triton.cdiv(Wout, BLOCK_T),
            N,
            triton.cdiv(OC, BLOCK_OC),
        )
        _conv1d_kernel[grid](
            x, weight, bias, out,
            N, C, W, OC, K, Wout,
            stride, padding, dilation,
            conv.bias is not None,
            BLOCK_T=BLOCK_T,
            BLOCK_OC=BLOCK_OC,
        )
        return out
