import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,        # [N, C_in, L]
    w_ptr,        # [C_out, C_in, K]
    b_ptr,        # [C_out]
    out_ptr,      # [N, C_out, L]
    N, L, C_out, H, W,
    C_in: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_m = tl.program_id(2)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < W

    # accumulate in fp32 to match fp32-accumulated golden; convert at store
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for cin in tl.static_range(C_in):
        for i in tl.static_range(K):
            a = tl.load(x_ptr + (pid_n * C_in + cin) * L + (m + H - i),
                        mask=m_mask, other=0.0).to(tl.float32)
            wc = tl.load(w_ptr + (pid_co * C_in + cin) * K + i).to(tl.float32)
            acc += a * wc

    bias = tl.load(b_ptr + pid_co).to(tl.float32)
    acc += bias

    tl.store(out_ptr + (pid_n * C_out + pid_co) * L + m, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        H = self.padding
        W = L
        x = torch.transpose(x, 1, self.transpose_dim)

        w1 = self.transpose.weight.detach()
        b1 = self.transpose.bias.detach()
        w2 = self.conv1d.weight.detach()
        b2 = self.conv1d.bias.detach()

        h1 = torch.empty((N, C_out, L), device=x.device, dtype=x.dtype)
        out = torch.empty((N, C_out, L), device=x.device, dtype=x.dtype)

        BM = 32
        grid = (N, C_out, triton.cdiv(W, BM))
        _conv1d_kernel[(grid)](x, w1, b1, h1, N, L, C_out, H, W,
                               C_in=C_in, K=K, BLOCK_M=BM)
        _conv1d_kernel[(grid)](h1, w2, b2, out, N, L, C_out, H, W,
                               C_in=C_out, K=K, BLOCK_M=BM)
        return out
