import torch
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_kernel_v3(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    N, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_C_IN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_l = tl.program_id(1)

    c_out_idx = tl.arange(0, BLOCK_C_OUT)
    c_in_idx = tl.arange(0, BLOCK_C_IN)

    # Accumulator for conv output: (BLOCK_C_OUT,)
    acc = tl.zeros((BLOCK_C_OUT,), dtype=X_ptr.dtype.element_ty)

    # Loop over kernel positions k (static unroll since K is constexpr)
    for k in range(K):
        # Load x[n, c_in, l + k] for all c_in: shape (BLOCK_C_IN,)
        x_mask = c_in_idx < C_in
        x_ptrs = X_ptr + pid_n * C_in * L + c_in_idx * L + (pid_l + k)
        x_val = tl.load(x_ptrs, mask=x_mask, other=0.0)  # (BLOCK_C_IN,)

        # Load W[c_out, c_in, k] for all c_out, c_in: shape (BLOCK_C_OUT, BLOCK_C_IN)
        # W layout: (C_out, C_in, K), so W[c_out, c_in, k] is at c_out*C_in*K + c_in*K + k
        w_mask = (c_out_idx[:, None] < C_out) & (c_in_idx[None, :] < C_in)
        w_ptrs = W_ptr + c_out_idx[:, None] * (C_in * K) + c_in_idx[None, :] * K + k
        w_val = tl.load(w_ptrs, mask=w_mask, other=0.0)  # (BLOCK_C_OUT, BLOCK_C_IN)

        # acc[c_out] += sum(c_in) W[c_out, c_in, k] * x[c_in]
        prod = w_val * x_val[None, :]  # (BLOCK_C_OUT, BLOCK_C_IN)
        acc += tl.sum(prod, axis=1)  # (BLOCK_C_OUT,)

    # Load bias
    b_mask = c_out_idx < C_out
    b = tl.load(B_ptr + c_out_idx, mask=b_mask, other=0.0)
    acc += b

    # Mask out invalid c_out for softmax
    acc = tl.where(c_out_idx < C_out, acc, float('-inf'))

    # Softmax over C_out dimension
    max_val = tl.max(acc, axis=0)
    exp_val = tl.exp(acc - max_val)
    sum_exp = tl.sum(exp_val, axis=0)
    softmax_out = exp_val / sum_exp

    # Store: Out[n, c_out, l]
    out_mask = c_out_idx < C_out
    out_ptrs = Out_ptr + pid_n * C_out * L_out + c_out_idx * L_out + pid_l
    tl.store(out_ptrs, softmax_out, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self._stride = stride
        self._padding = padding
        self._dilation = dilation

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        stride = self._stride
        padding = self._padding
        dilation = self._dilation

        effective_K = (K - 1) * dilation + 1
        L_out = (L + 2 * padding - effective_K) // stride + 1

        if padding > 0:
            x_padded = torch.nn.functional.pad(x, (padding, padding))
            L_padded = L + 2 * padding
        else:
            x_padded = x
            L_padded = L

        out = torch.empty((N, C_out, L_out), dtype=x.dtype, device=x.device)

        BLOCK_C_OUT = triton.next_power_of_2(C_out)
        BLOCK_C_IN = triton.next_power_of_2(C_in)

        if stride == 1 and dilation == 1:
            grid = (N, L_out)
            _conv1d_softmax_kernel_v3[grid](
                x_padded, self.conv1d.weight, self.conv1d.bias, out,
                N, C_in, C_out, L_padded, L_out,
                K=K,
                BLOCK_C_OUT=BLOCK_C_OUT,
                BLOCK_C_IN=BLOCK_C_IN,
            )
        else:
            conv_out = self.conv1d(x)
            out = torch.nn.functional.softmax(conv_out, dim=1)

        return out
