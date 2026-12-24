import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_pool_kernel(
    x_ptr,        # [N, C_in, H_in, W_in]
    weight_ptr,   # [C_out, C_in, K, K]
    bias_ptr,     # [C_out]
    out_ptr,      # [N, C_out, H_out, W_out]  (pooled spatial dims)
    H_in, W_in, H_out, W_out,
    K, S, P, OP,
    C_in, C_out,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # program id 0 -> C_out tile, 1 -> (batch, ph, pw) tile
    pid_m = tl.program_id(0)
    pid_p = tl.program_id(1)

    b = pid_p // (H_out * W_out)
    rem = pid_p % (H_out * W_out)
    ph = rem // W_out
    pw = rem % W_out

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    m_mask = rm < C_out
    n_mask = rn < C_in
    k_mask = rk < K * K

    # weight[m, n, k]  where weight layout [C_out, C_in, K, K]
    w_ptrs = weight_ptr + rm[:, None, None] * (C_in * K * K) \
                        + rn[None, :, None] * (K * K) \
                        + rk[None, None, :]
    w = tl.load(w_ptrs, mask=(m_mask[:, None, None]) & (n_mask[None, :, None]) & (k_mask[None, None, :]),
                other=0.0)

    # x[b, n, h, w]  with h = 2*ph + kh, w = 2*pw + kw
    x_base = x_ptr + b * (C_in * H_in * W_in) + rn[:, None] * (H_in * W_in)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            h = 2 * ph + kh
            w = 2 * pw + kw
            xok = (h >= 0) & (h < H_in) & (w >= 0) & (w < W_in)
            if xok:
                xv = tl.load(x_base + h * W_in + w, mask=n_mask, other=0.0)
                k_idx = kh * K + kw
                w_slice = tl.sum(tl.where(rk[None, None, :] == k_idx, w, 0.0), axis=2)
                acc += w_slice * xv[None, :]

    bias = tl.load(bias_ptr + rm, mask=m_mask, other=0.0)
    acc = acc + bias[:, None]
    acc = tl.maximum(acc, 0.0)  # ReLU

    out_idx = ((b * C_out + rm) * H_out + ph) * W_out + pw
    tl.store(out_ptr + out_idx, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias

        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )
        self.sequential = nn.Sequential(nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding

        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP
        ph_out = H_out // 2
        pw_out = W_out // 2

        x = x.contiguous()
        weight = self.deconv.weight
        bias = self.deconv.bias if self.has_bias else None

        out = torch.empty((N, C_out, ph_out, pw_out), device=x.device, dtype=x.dtype)

        BLOCK_M = max(1, triton.next_power_of_2(C_out))
        BLOCK_N = max(1, triton.next_power_of_2(C_in))
        BLOCK_K = max(1, triton.next_power_of_2(K * K))

        grid = (1, N * ph_out * pw_out)
        _deconv_pool_kernel[grid](
            x, weight, bias, out,
            H_in, W_in, ph_out, pw_out,
            K, S, P, OP, C_in, C_out,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
