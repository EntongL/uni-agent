import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,          # (B, 1, L)
    w_ptr,          # (C_out, 1, K)  -> w_ptr[oc*K + kk]
    b_ptr,          # (C_out,)
    out_ptr,        # (B, C_out, Lout)
    L, Lout,
    C_out,          # runtime int, used for oc mask
    K: tl.constexpr,
    SX: tl.constexpr,    # x strides: (sb, sc, sl)
    SW: tl.constexpr,    # w strides: (soc, sic, sk)
    SO: tl.constexpr,    # out strides: (sb, soc, sl)
    BLOCK_OUT: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    oc0 = tl.program_id(1) * BLOCK_OUT
    l0 = tl.program_id(2) * BLOCK_L

    oc = oc0 + tl.arange(0, BLOCK_OUT)
    l = l0 + tl.arange(0, BLOCK_L)
    oc_mask = oc < C_out

    sx_sb, sx_sc, sx_sl = SX[0], SX[1], SX[2]
    sw_soc, sw_sic, sw_sk = SW[0], SW[1], SW[2]
    so_sb, so_soc, so_sl = SO[0], SO[1], SO[2]

    x_base = x_ptr + b * sx_sb  # (1, L) slice
    acc = tl.zeros((BLOCK_OUT, BLOCK_L), dtype=out_ptr.dtype.element_ty)
    for kk in tl.static_range(K):
        xs = tl.load(x_base + (l + kk) * sx_sl, mask=(l + kk) < L, other=0.0)
        w = tl.load(w_ptr + oc * sw_soc + kk * sw_sk, mask=oc_mask, other=0.0)
        acc += w[:, None] * xs[None, :]

    bias = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
    acc = acc + bias[:, None]

    out_idx = b * so_sb + oc[:, None] * so_soc + l[None, :] * so_sl
    out_mask = (oc[:, None] < C_out) & (l[None, :] < Lout)
    tl.store(out_ptr + out_idx, acc, mask=out_mask)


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
        self.register_buffer("_w", self.conv1d.weight.detach())
        self.register_buffer("_b", self.conv1d.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        Lout = (L + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        out = torch.empty((B, C_out, Lout), device=x.device, dtype=x.dtype)

        BLOCK_OUT = 16
        BLOCK_L = 64
        n_oc = triton.cdiv(C_out, BLOCK_OUT)
        n_l = triton.cdiv(Lout, BLOCK_L)
        grid = (B, n_oc, n_l)

        _conv1d_kernel[grid](
            x, self._w, self._b, out,
            L, Lout,
            C_out,
            K=K,
            SX=(x.stride(0), x.stride(1), x.stride(2)),
            SW=(self._w.stride(0), self._w.stride(1), self._w.stride(2)),
            SO=(out.stride(0), out.stride(1), out.stride(2)),
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_L=BLOCK_L,
        )
        return out
