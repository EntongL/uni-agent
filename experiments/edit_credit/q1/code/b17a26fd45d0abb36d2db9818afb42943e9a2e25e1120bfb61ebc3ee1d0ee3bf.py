import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton Conv1d kernel (im2col + tl.sum) -- the actual compute path.
#
# Computes a strided 1-D convolution (bias=True) directly from the input
# tensor.  For each output spatial position `l` we gather the receptive window
# (K*C values) from X and accumulate the inner product with the transposed
# weight matrix WT [K*C, O], then add the per-output-channel bias.  The
# multiply-accumulate is a per-tile tl.sum (no tl.dot, so no TF32 truncation),
# done in float32; all reads use tl.load and the result is written with
# tl.store.  This is algebraically identical to a dense Conv1d forward.
#
# WT layout: WT[k*C + c, o] = weight[o, c, k]; element (kc, o) at flat kc*O + o.
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(
    X, WT, B, OUT,
    N, C, K, O, L, Lout,
    stride, dilation, pad,
    BLOCK_M: tl.constexpr,   # output spatial positions per program
    BLOCK_N: tl.constexpr,   # output channels per program
    KMC: tl.constexpr,       # K*C (im2col feature width)
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n = tl.program_id(2)

    m_rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_rows < Lout

    n_rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output channels o
    n_mask = n_rows < O

    kc = tl.arange(0, KMC)
    k = kc // C
    c = kc % C

    # input spatial index for each (m, k): l*stride - pad + k*dilation
    in_l = m_rows[:, None] * stride - pad + k[None, :] * dilation
    in_valid = (in_l >= 0) & (in_l < L)

    # gather X[n, c, in_l] -> [BLOCK_M, KMC]
    c_off = tl.broadcast_to((n * C + c)[None, :], (BLOCK_M, KMC))
    x_off = c_off * L + in_l
    xg = tl.load(X + x_off, mask=(m_mask[:, None] & in_valid), other=0.0)

    # WT[kc, o] at flat kc*O + o -> [KMC, BLOCK_N]
    w = tl.load(WT + kc[:, None] * O + n_rows[None, :],
                mask=n_mask[None, :], other=0.0)

    # out[m, o] = sum_kc xg[m, kc] * w[kc, o]  (inner product over K*C)
    acc = tl.sum(xg[:, :, None] * w[None, :, :], 1)

    b = tl.load(B + n_rows, mask=n_mask, other=0.0)
    acc = acc + b[None, :]

    out_off = ((n * O + n_rows[None, :]) * Lout + m_rows[:, None])
    tl.store(OUT + out_off, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        # Conv1d operator (bias=True mirrors the reference default).  Its
        # weight/bias parameters are exactly what the Triton kernel multiplies.
        self.conv1d = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        K = self.kernel_size
        O = self.out_channels
        stride = self.stride
        dilation = self.dilation
        pad = self.padding
        Lout = (L + 2 * pad - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((N, O, Lout), device=x.device, dtype=x.dtype)

        # Build WT [K*C, O] with WT[k*C + c, o] = weight[o, c, k].
        w = self.conv1d.weight.data  # [O, C, K]
        WT = torch.empty((K * C, O), device=x.device, dtype=x.dtype)
        for k in range(K):
            for c in range(C):
                WT[k * C + c, :] = w[:, c, k]   # column o = w[o, c, k]

        bias = self.conv1d.bias.data  # [O]

        BLOCK_M = 16
        BLOCK_N = 64
        KMC = triton.next_power_of_2(K * C)

        grid = (triton.cdiv(Lout, BLOCK_M), triton.cdiv(O, BLOCK_N), N)
        _conv1d_kernel[grid](
            x, WT, bias, out,
            N, C, K, O, L, Lout,
            stride, dilation, pad,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, KMC=KMC,
        )
        return out
