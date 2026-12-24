import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constpad1d_transpose_kernel(
    X, OUT,
    M, N,          # x shape: (M, N)
    P0, P1,        # pad left, pad right
    PV,            # pad value
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # After transpose(0,1): xT has shape (N, M). xT[i, k] = x[k, i]
    # ConstantPad1d pads last dim (size M) by P0 left, P1 right -> out shape (N, M + P0 + P1)
    # out[i, j] = xT[i, j - P0] = x[j - P0, i] if P0 <= j < P0 + M else PV
    pid_i = tl.program_id(0)   # over N (rows of out)
    pid_j = tl.program_id(1)   # over (M + P0 + P1) cols of out

    offs_i = pid_i * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_N + tl.arange(0, BLOCK_N)

    # source column in x is (j - P0), source row in x is i
    src_col = offs_j - P0

    # x is (M, N): x[row=src_col, col=offs_i]
    x_ptrs = X + src_col[:, None] * N + offs_i[None, :]
    col_valid = (src_col >= 0) & (src_col < M)
    row_valid = offs_i < N
    mask = col_valid[:, None] & row_valid[None, :]

    vals = tl.load(x_ptrs, mask=mask, other=0.0)
    valid = col_valid[:, None] & row_valid[None, :]
    out_val = tl.where(valid, vals, PV)

    out_width = M + P0 + P1
    out_ptrs = OUT + offs_i[:, None] * out_width + offs_j[None, :]
    out_mask = (offs_i < N)[:, None] & (offs_j < out_width)[None, :]
    tl.store(out_ptrs, out_val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        dim1 = self.dim1
        dim2 = self.dim2
        p0, p1 = self.pad_size
        pv = float(self.pad_value)

        if x.dim() == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape  # x (M, N); xT (N, M); out (N, M + p0 + p1)
            out_width = M + p0 + p1
            out = torch.empty((N, out_width), device=x.device, dtype=x.dtype)
            BLOCK_M = 32
            BLOCK_N = 32
            grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(out_width, BLOCK_N))
            _constpad1d_transpose_kernel[grid](
                x, out, M, N, p0, p1, pv,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out

        # General fallback path (kept for signature compatibility).
        xt = torch.transpose(x, dim1, dim2)
        nd = xt.dim()
        pad_full = [0, 0] * nd
        pad_full[-2] = p0
        pad_full[-1] = p1
        return torch.nn.functional.pad(xt, pad_full, value=self.pad_value)


# Define the inputs for the model
def get_inputs():
    batch_size = 16
    sequence_length = 128
    x = torch.randn(batch_size, sequence_length)
    return [x]


# Define the required inputs for initialization
def get_init_inputs():
    dim1 = 0
    dim2 = 1
    pad_size = (3, 3)
    pad_value = 0
    return [dim1, dim2, pad_size, pad_value]
