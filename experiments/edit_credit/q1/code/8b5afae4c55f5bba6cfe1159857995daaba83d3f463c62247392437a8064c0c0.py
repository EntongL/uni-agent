import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Kernel: one 1-D conv layer.  input (B, C_in, L) -> output (B, C_out, L)
#  y[b, co, i] = sum_{ci, k} x[b, ci, i - pad + k] * w[co, ci, k] + bias[co]
# ----------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(X, W, BIAS, Y,
                   B, C_IN, C_OUT, L, K, PAD,
                   BLOCK_I: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_co = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < L

    acc = tl.zeros((BLOCK_I,), dtype=X.dtype.element_ty)

    for ci in range(C_IN):
        x_base = X + pid_b * C_IN * L + ci * L
        for k in range(K):
            src = offs_i - PAD + k
            valid = mask_i & (src >= 0) & (src < L)
            xv = tl.load(x_base + src, mask=valid, other=0.0)
            wv = tl.load(W + pid_co * C_IN * K + ci * K + k)
            acc += xv * wv

    bias = tl.load(BIAS + pid_co)
    acc += bias

    y_base = Y + pid_b * C_OUT * L + pid_co * L
    tl.store(y_base + offs_i, acc, mask=mask_i)


# ----------------------------------------------------------------------------
# Kernel: transpose x (B, dim_a, dim_b) so that the two dims swap.
#   y[b, dim_b_idx, dim_a_idx] = x[b, dim_a_idx, dim_b_idx]
# Grid: (num_tiles_of_dim_b, dim_a, B).  Each program handles one
# (dim_a, b) row and a tile of dim_b.
# ----------------------------------------------------------------------------
@triton.jit
def _transpose_kernel(X, Y, DA, DB, B,
                      BLOCK_DB: tl.constexpr):
    pid_db = tl.program_id(0)
    pid_da = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_db = pid_db * BLOCK_DB + tl.arange(0, BLOCK_DB)
    mask_db = offs_db < DB

    # x[b, da, db]
    xptr = X + (pid_b * DA + pid_da) * DB + offs_db
    xv = tl.load(xptr, mask=mask_db, other=0.0)
    # y[b, db, da]
    yptr = Y + (pid_b * DB + offs_db) * DA + pid_da
    tl.store(yptr, xv, mask=mask_db)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        PAD = self.padding

        # transpose(x, 1, self.transpose_dim)
        if self.transpose_dim == 1:
            xt = x
        else:
            # x shape (B, C_in, L); swap dims 1 and transpose_dim
            xt = torch.empty((B, L, C_in), dtype=x.dtype, device=x.device)
            # x[b, ci, i] -> xt[b, i, ci]  (transpose_dim assumed == 2)
            BLOCK_DB = 64
            grid_t = (triton.cdiv(L, BLOCK_DB), C_in, B)
            _transpose_kernel[(grid_t)](x, xt, C_in, L, B, BLOCK_DB=BLOCK_DB)

        # conv1
        mid = torch.empty((B, C_out, L), dtype=x.dtype, device=x.device)
        w1 = self.transpose.weight
        b1 = self.transpose.bias
        BLOCK_I = 32
        grid1 = (triton.cdiv(L, BLOCK_I), B, C_out)
        _conv1d_kernel[(grid1)](xt, w1, b1, mid,
                                B, C_in, C_out, L, K, PAD,
                                BLOCK_I=BLOCK_I)

        # conv2
        out = torch.empty((B, C_out, L), dtype=x.dtype, device=x.device)
        w2 = self.conv1d.weight
        b2 = self.conv1d.bias
        grid2 = (triton.cdiv(L, BLOCK_I), B, C_out)
        _conv1d_kernel[(grid2)](mid, w2, b2, out,
                                B, C_out, C_out, L, K, PAD,
                                BLOCK_I=BLOCK_I)
        return out
