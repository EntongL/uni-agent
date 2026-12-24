import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linear_kernel(
    x1_ptr, x2_ptr, w_ptr, bias_ptr, out_ptr,
    N1, N2, OUT,
    stride_w_out, stride_w_in,
    stride_b_out,
    stride_o_row,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    o_off = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)

    n_mask = n_off < N1 * N2
    o_mask = o_off < OUT

    i = n_off // N2
    j = n_off % N2
    i_mask = n_mask
    j_mask = n_mask

    v0 = tl.load(x1_ptr + i, mask=i_mask, other=0.0)
    v1 = tl.load(x2_ptr + j, mask=j_mask, other=0.0)

    # combined grid: [v0, v1]
    acc = v0 * 1.0 + v1 * 0.0  # placeholder to keep v0 used

    # weight: [OUT, IN] with IN=2 ; we need combined @ W^T + bias
    # W^T[feat, out] = W[out, feat]
    # out = v0 * W[o,0] + v1 * W[o,1] + bias[o]
    w0 = tl.load(w_ptr + o_off * stride_w_out + 0 * stride_w_in, mask=o_mask, other=0.0)
    w1 = tl.load(w_ptr + o_off * stride_w_out + 1 * stride_w_in, mask=o_mask, other=0.0)

    res = v0[:, None] * w0[None, :] + v1[:, None] * w1[None, :]

    if HAS_BIAS:
        b = tl.load(bias_ptr + o_off * stride_b_out, mask=o_mask, other=0.0)
        res = res + b[None, :]

    tl.store(
        out_ptr + n_off[:, None] * stride_o_row + o_off[None, :],
        res,
        mask=n_mask[:, None] & o_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool

    def forward(self, x1, x2):
        N1 = x1.shape[0]
        N2 = x2.shape[0]
        rows = N1 * N2
        OUT = self.out_features
        dev = x1.device
        out = torch.empty((rows, OUT), device=dev, dtype=x1.dtype)

        w = self.linear.weight
        bias = self.linear.bias if self.bias_bool is not None else None

        BLOCK_N = 32
        BLOCK_OUT = 16
        grid = (triton.cdiv(rows, BLOCK_N), triton.cdiv(OUT, BLOCK_OUT))
        _meshgrid_linear_kernel[grid](
            x1, x2, w, bias if bias is not None else w, out,
            N1, N2, OUT,
            w.stride(0), w.stride(1),
            1 if bias is not None else 0,
            out.stride(0),
            HAS_BIAS=bias is not None,
            BLOCK_N=BLOCK_N,
            BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )
        return out
