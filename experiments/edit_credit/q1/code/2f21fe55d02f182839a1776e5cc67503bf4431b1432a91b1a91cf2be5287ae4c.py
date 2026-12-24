import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    X, W, B, Out,
    N, C_in, C_out, L, K, L_out,
    BLOCK_T: tl.constexpr,
    BLOCK_IC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_t = tl.program_id(2)

    t_start = pid_t * BLOCK_T
    t_offsets = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < L_out

    acc = tl.zeros((BLOCK_T,), dtype=X.dtype.element_ty)

    for ic_start in range(0, C_in, BLOCK_IC):
        ic_offsets = ic_start + tl.arange(0, BLOCK_IC)
        k_offsets = tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K

        # x_ptrs: (BLOCK_IC, BLOCK_T, BLOCK_K) -> x[n, ic, t_start + t + k]
        # We load a 3D tile: for each ic, each t, each k
        # x[n, ic, t+k] where t in [t_start, t_start+BLOCK_T), k in [0, BLOCK_K)
        # Actually let's do: for each k, load (BLOCK_IC, BLOCK_T) and multiply by w[oc, ic, k]

        for k in range(0, BLOCK_K):
            k_val = k  # scalar int
            x_ptrs = X + pid_n * C_in * L + ic_offsets[:, None] * L + (t_start + t_offsets[None, :] + k)
            x_mask = (t_start + t_offsets[None, :] + k) < L
            x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)  # (BLOCK_IC, BLOCK_T)

            # w[oc, ic, k] shape: (BLOCK_IC,)
            w_ptrs = W + pid_oc * C_in * K + ic_offsets * K + k
            w_tile = tl.load(w_ptrs)  # (BLOCK_IC,)

            # acc += sum_ic(x_tile[ic, t] * w_tile[ic])
            acc += tl.sum(x_tile * w_tile[:, None], axis=0)

    # Add bias
    b_val = tl.load(B + pid_oc)
    acc += b_val

    # ReLU
    acc = tl.maximum(acc, 0.0)

    # Store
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

        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        BLOCK_IC = 64
        BLOCK_K = K  # kernel_size is small (3), use as constexpr

        grid = (N, C_out, triton.cdiv(L_out, BLOCK_T))
        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            N, C_in, C_out, L, K, L_out,
            BLOCK_T=BLOCK_T,
            BLOCK_IC=BLOCK_IC,
            BLOCK_K=BLOCK_K,
        )
        return out
