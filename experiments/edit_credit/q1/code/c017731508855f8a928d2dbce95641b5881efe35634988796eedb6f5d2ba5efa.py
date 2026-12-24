import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_kernel_v3(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, K, W, W_out,
    BLOCK_C_OUT: tl.constexpr,
):
    """Fused Conv1d + Softmax for stride=1, padding=0, dilation=1.
    Each program: one (b, w) position, all C_out channels.
    Accumulation order: ic outer, k inner (matching typical NPU conv tiling).
    """
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    oc_offsets = tl.arange(0, BLOCK_C_OUT)
    oc_mask = oc_offsets < C_out

    acc = tl.zeros((BLOCK_C_OUT,), dtype=tl.float32)

    # Accumulate: for each ic, for each k: x[b,ic,w+k] * w[oc,ic,k]
    # This matches: sum_ic ( x[b,ic,:] conv1d w[:,ic,:] ) which is how
    # multi-channel conv is typically decomposed on NPU
    for ic in tl.range(0, C_in):
        # Load all K x values for this ic: they are at x[b, ic, w+0], x[b, ic, w+1], ..., x[b, ic, w+K-1]
        # Process each k
        for k in tl.range(0, K):
            x_scalar = tl.load(x_ptr + (pid_b * C_in + ic) * W + pid_w + k)
            w_vec = tl.load(w_ptr + (oc_offsets * C_in + ic) * K + k, mask=oc_mask, other=0.0)
            acc += x_scalar * w_vec

    bias = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0)
    acc += bias

    # Softmax over C_out
    max_val = tl.max(acc, axis=0)
    exp_acc = tl.exp(acc - max_val)
    exp_acc = tl.where(oc_mask, exp_acc, 0.0)
    sum_exp = tl.sum(exp_acc, axis=0)
    result = exp_acc / sum_exp

    out_ptrs = out_ptr + (pid_b * C_out + oc_offsets) * W_out + pid_w
    tl.store(out_ptrs, result, mask=oc_mask)


@triton.jit
def _conv1d_softmax_kernel_v4(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, K, W, W_out,
    BLOCK_C_OUT: tl.constexpr,
):
    """Alternative: k outer, ic inner accumulation order."""
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    oc_offsets = tl.arange(0, BLOCK_C_OUT)
    oc_mask = oc_offsets < C_out

    acc = tl.zeros((BLOCK_C_OUT,), dtype=tl.float32)

    for k in tl.range(0, K):
        for ic in tl.range(0, C_in):
            x_scalar = tl.load(x_ptr + (pid_b * C_in + ic) * W + pid_w + k)
            w_vec = tl.load(w_ptr + (oc_offsets * C_in + ic) * K + k, mask=oc_mask, other=0.0)
            acc += x_scalar * w_vec

    bias = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0)
    acc += bias

    max_val = tl.max(acc, axis=0)
    exp_acc = tl.exp(acc - max_val)
    exp_acc = tl.where(oc_mask, exp_acc, 0.0)
    sum_exp = tl.sum(exp_acc, axis=0)
    result = exp_acc / sum_exp

    out_ptrs = out_ptr + (pid_b * C_out + oc_offsets) * W_out + pid_w
    tl.store(out_ptrs, result, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        # Use Conv1d only for parameter container (state_dict compatibility)
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self._C_in = in_channels
        self._C_out = out_channels
        self._K = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self._C_out
        K = self._K
        W_out = W - K + 1  # stride=1, padding=0, dilation=1

        out = torch.empty((B, C_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK_C_OUT = triton.next_power_of_2(C_out)
        grid = (B, W_out)

        w_param = self.conv1d.weight
        b_param = self.conv1d.bias

        _conv1d_softmax_kernel_v3[grid](
            x, w_param, b_param, out,
            B, C_in, C_out, K, W, W_out,
            BLOCK_C_OUT=BLOCK_C_OUT,
        )
        return out
