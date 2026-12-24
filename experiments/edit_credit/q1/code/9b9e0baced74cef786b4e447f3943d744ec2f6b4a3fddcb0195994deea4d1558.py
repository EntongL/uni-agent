import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C_in, C_out, K, L_in, L_out,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [N]

    # x is (B, C_in, L_in); C_in == 1. x[b, 0, n] at flat offset b*L_in + n
    x_base = x_ptr + offs_m * C_in * L_in
    # w is (C_out, C_in, K); C_in == 1. w[o, 0, k] at flat offset o*K + k
    w_base = w_ptr + offs_n * C_in * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        offs_in = offs_m + k
        # offs_in >= 0 always (padding=0); offs_in < L_in is the real bound
        m_x = offs_in < L_in          # [M]
        m_w = offs_n < C_out          # [N]
        xv = tl.load(x_base + offs_in, mask=m_x, other=0.0)   # [M]
        wv = tl.load(w_base + k, mask=m_w, other=0.0)         # [N]
        acc += xv[:, None] * wv[None, :]                       # [M,N]

    if HAS_BIAS:
        m_bw = offs_n < C_out                                   # [N]
        bv = tl.load(b_ptr + offs_n, mask=m_bw, other=0.0)      # [N]
        acc += tl.trans(tl.reshape(bv, (BLOCK_N, 1)))           # [1,N]

    m_yrow = offs_m < L_out                                     # [M]
    m_ycol = offs_n < C_out                                     # [N]
    m_y = tl.trans(tl.reshape(m_yrow, (BLOCK_M, 1))) \
        & tl.reshape(m_ycol, (1, BLOCK_N))                      # [M,N]
    y_base = y_ptr + offs_m * C_out * L_out                     # [M]
    yoff = tl.reshape(offs_n, (1, BLOCK_N))                     # [1,N]
    tl.store(y_base + yoff, acc, mask=m_y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride != 1 or self.dilation != 1 or self.in_channels != 1:
            return self.conv1d(x)

        x = x.contiguous()
        w = self.conv1d.weight.contiguous()
        b = self.conv1d.bias
        B, C_in, L_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = (L_in - K) // self.stride + 1

        y = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(L_out, BLOCK_M), triton.cdiv(C_out, BLOCK_N))
        _conv1d_kernel[grid](
            x, w, b, y,
            B, C_in, C_out, K, L_in, L_out,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            HAS_BIAS=self.bias,
        )
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size = 16
    in_channels = 1
    out_channels = 64
    kernel_size = 3
    width = 256
    x = torch.randn(batch_size, in_channels, width)
    ref = Model(in_channels, out_channels, kernel_size)
    mine = ModelNew(in_channels, out_channels, kernel_size)
    mine.conv1d.weight = ref.conv1d.weight
    mine.conv1d.bias = ref.conv1d.bias
    a = ref(x)
    bb = mine(x)
    print("shape", a.shape, bb.shape)
    print("max abs err", (a - bb).abs().max().item())
