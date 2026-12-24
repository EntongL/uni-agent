import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_k3_kernel(
    X, W, B, Out,
    N, C_in, C_out, L, L_out,
    BLOCK_T: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    # Grid: (N * C_out,)
    # Computes conv1d with K=3, stores float result
    pid_nc = tl.program_id(0)
    pid_n = pid_nc // C_out
    pid_oc = pid_nc % C_out

    for t_tile_start in range(0, L_out, BLOCK_T):
        t_offsets = t_tile_start + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < L_out

        acc = tl.zeros((BLOCK_T,), dtype=X.dtype.element_ty)

        for ic_start in range(0, C_in, BLOCK_IC):
            ic_offsets = ic_start + tl.arange(0, BLOCK_IC)

            # k=0
            x_ptrs0 = X + pid_n * C_in * L + ic_offsets[:, None] * L + t_offsets[None, :]
            x_mask0 = (t_offsets[None, :] + 0) < L
            x0 = tl.load(x_ptrs0, mask=x_mask0, other=0.0)
            w_ptrs0 = W + pid_oc * C_in * 3 + ic_offsets * 3 + 0
            w0 = tl.load(w_ptrs0)
            acc += tl.sum(x0 * w0[:, None], axis=0)

            # k=1
            x_ptrs1 = X + pid_n * C_in * L + ic_offsets[:, None] * L + (t_offsets[None, :] + 1)
            x_mask1 = (t_offsets[None, :] + 1) < L
            x1 = tl.load(x_ptrs1, mask=x_mask1, other=0.0)
            w_ptrs1 = W + pid_oc * C_in * 3 + ic_offsets * 3 + 1
            w1 = tl.load(w_ptrs1)
            acc += tl.sum(x1 * w1[:, None], axis=0)

            # k=2
            x_ptrs2 = X + pid_n * C_in * L + ic_offsets[:, None] * L + (t_offsets[None, :] + 2)
            x_mask2 = (t_offsets[None, :] + 2) < L
            x2 = tl.load(x_ptrs2, mask=x_mask2, other=0.0)
            w_ptrs2 = W + pid_oc * C_in * 3 + ic_offsets * 3 + 2
            w2 = tl.load(w_ptrs2)
            acc += tl.sum(x2 * w2[:, None], axis=0)

        b_val = tl.load(B + pid_oc)
        acc += b_val

        out_ptrs = Out + pid_n * C_out * L_out + pid_oc * L_out + t_offsets
        tl.store(out_ptrs, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        conv_out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        BLOCK_IC = 64

        grid = (N * C_out,)
        _conv1d_k3_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, conv_out,
            N, C_in, C_out, L, L_out,
            BLOCK_T=BLOCK_T,
            BLOCK_IC=BLOCK_IC,
        )
        result = torch.ge(conv_out, torch.tensor(0.0, device=x.device))
        return result
