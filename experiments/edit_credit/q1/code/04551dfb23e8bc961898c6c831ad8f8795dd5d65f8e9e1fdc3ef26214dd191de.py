import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_pool_conv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L_in, L_out, K,
    L_in_i32, L_out_i32,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)

    # ---- AdaptiveAvgPool1d: L_in -> L_out (floor mode, matches torch) ----
    # pooled[ci, po] = mean over j in [floor(po*L_in/L_out), floor((po+1)*L_in/L_out))
    ci = tl.arange(0, 16)
    po = tl.arange(0, 16)
    ci_mask = ci < C_in
    po_mask = po < L_out

    start = (po * L_in_i32) // L_out_i32
    end = ((po + 1) * L_in_i32) // L_out_i32
    cnt = end - start

    # x layout: [B, C_in, L_in], stride (C_in*L_in, L_in, 1)
    x_base = x_ptr + pid_b * (C_in * L_in)
    j = tl.arange(0, 64)
    j_mask = j < L_in
    # x_vals[ci, j] = x[b, ci, j]
    x_vals = tl.load(x_base + ci[:, None] * L_in + j[None, :],
                     mask=ci_mask[:, None] & j_mask[None, :], other=0.0)
    # in_win[po, j] = start[po] <= j < end[po]
    in_win = (j[None, :] >= start[:, None]) & (j[None, :] < end[:, None])
    in_win = in_win & po_mask[:, None]
    # pooled[ci, po] = sum_j x_vals[ci,j] * in_win[po,j] / cnt[po]
    pooled = tl.sum(tl.where(in_win[None, :, :], x_vals[:, None, :], 0.0), axis=2)
    pooled = pooled / cnt[None, :]
    # pooled shape (ci, po)

    # ---- Conv1d: out[co, po] = sum_ci sum_k w[co,ci,k] * pooled[ci, po+k] + b[co] ----
    po_out = tl.arange(0, 16)
    po_out_mask = po_out < L_out
    ci2 = tl.arange(0, 16)
    ci2_mask = ci2 < C_in
    k = tl.arange(0, 16)
    k_mask = k < K

    # pooled_gather[ci, po_out, k] = pooled[ci, po_out + k]
    pidx = po_out[:, None] + k[None, :]
    pidx_mask = (pidx < L_out) & po_out_mask[:, None] & k_mask[None, :]
    po_axis = tl.arange(0, 16)
    eq = (po_axis[None, None, :] == pidx[:, None, :])  # (po_out, k, po)
    eq = eq & pidx_mask[:, :, None]
    pooled_gather = tl.sum(pooled[:, None, :] * tl.where(eq, 1.0, 0.0), axis=2)
    # pooled_gather shape (ci, po_out, k)

    # w[co, ci, k]
    w_base = w_ptr + pid_co * (C_in * K)
    w_vals = tl.load(w_base + ci2[:, None] * K + k[None, :],
                     mask=ci2_mask[:, None] & k_mask[None, :], other=0.0)
    # conv[po_out] = sum_ci sum_k w[ci,k] * pooled_gather[ci, po_out, k]
    prod = pooled_gather * w_vals[:, None, :]  # (ci, po_out, k)
    conv = tl.sum(prod, axis=0)  # (po_out, k)
    conv = tl.sum(conv, axis=1)  # (po_out,)

    b_val = tl.load(b_ptr + pid_co)
    out_vals = conv + b_val

    out_base = out_ptr + pid_b * (C_out * L_out) + pid_co * L_out
    tl.store(out_base + po_out, out_vals, mask=po_out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.weight = nn.Parameter(
            torch.empty(output_channels, input_channels, kernel_size))
        # match nn.Conv1d default weight init (kaiming_uniform_, default a=sqrt(5))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        B, C_in, L_in = x.shape
        C_out = self.output_channels
        L_out = self.pool_length
        K = self.kernel_size
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)
        grid = (B, C_out)
        _fused_pool_conv_kernel[grid](
            x, w, b, out,
            B, C_in, C_out, L_in, L_out, K,
            L_in, L_out,
        )
        return out
