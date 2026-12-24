import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,          # (B, C_in=1, L)  contiguous
    w_ptr,          # (C_out, C_in=1, K)  contiguous  -> w_ptr[oc*SW_SOC + kk*SW_SK]
    b_ptr,          # (C_out,)
    out_ptr,        # (B, C_out, Lout)  contiguous
    L, Lout, C_out,
    K: tl.constexpr,
    SX_SB: tl.constexpr, SX_SL: tl.constexpr,
    SW_SOC: tl.constexpr, SW_SK: tl.constexpr,
    SO_SB: tl.constexpr, SO_SOC: tl.constexpr, SO_SL: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    oc0 = tl.program_id(1) * BLOCK_OUT
    l0 = tl.program_id(2) * BLOCK_L

    oc = oc0 + tl.arange(0, BLOCK_OUT)
    l = l0 + tl.arange(0, BLOCK_L)
    oc_mask = oc < C_out

    x_base = x_ptr + b * SX_SB  # (C_in=1, L) slice; C_in=1 so no ic offset
    acc = tl.zeros((BLOCK_OUT, BLOCK_L), dtype=tl.float32)
    for kk in tl.static_range(K):
        # valid torch.conv1d (stride=1, pad=0, dilation=1): out[l] = sum_kk w[kk]*x[l-kk]
        src = l - kk
        xs = tl.load(x_base + src * SX_SL, mask=(src >= 0) & (src < L), other=0.0).to(tl.float32)
        # scalar per output channel; broadcast across the (BLOCK_OUT, BLOCK_L) tile
        w = tl.load(w_ptr + oc * SW_SOC + kk * SW_SK, mask=oc_mask, other=0.0).to(tl.float32)
        acc += w[:, None] * xs[None, :]

    bias = tl.load(b_ptr + oc, mask=oc_mask, other=0.0).to(tl.float32)
    acc = acc + bias[:, None]

    out_idx = b * SO_SB + oc[:, None] * SO_SOC + l[None, :] * SO_SL
    out_mask = (oc[:, None] < C_out) & (l[None, :] < Lout)
    tl.store(out_ptr + out_idx, acc.to(out_ptr.element_ty), mask=out_mask)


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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias_enabled = bias

        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self.register_buffer("_w", self.conv1d.weight.detach().contiguous())
        self.register_buffer("_b", self.conv1d.bias.detach().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        pad = self.padding
        dil = self.dilation
        Lout = (L + 2 * pad - dil * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, Lout), device=x.device, dtype=x.dtype)

        BLOCK_OUT = 16
        BLOCK_L = 64
        n_oc = triton.cdiv(C_out, BLOCK_OUT)
        n_l = triton.cdiv(Lout, BLOCK_L)
        grid = (B, n_oc, n_l)

        _conv1d_kernel[grid](
            x, self._w, self._b, out,
            L, Lout, C_out,
            K=K,
            SX_SB=x.stride(0), SX_SL=x.stride(2),
            SW_SOC=self._w.stride(0), SW_SK=self._w.stride(2),
            SO_SB=out.stride(0), SO_SOC=out.stride(1), SO_SL=out.stride(2),
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_L=BLOCK_L,
        )
        return out
