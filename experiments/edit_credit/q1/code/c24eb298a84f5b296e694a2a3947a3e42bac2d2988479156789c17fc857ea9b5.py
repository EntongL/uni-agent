import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, length,
    kernel_size, stride, padding, dilation,
    pad_left, pad_right, pad_value,
    out_length,
    BLOCK_N: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_start = pid_n * BLOCK_N
    n_idx = tl.arange(0, BLOCK_N)
    n_mask = (n_idx < out_length)[None, :]  # (1, BLOCK_N)

    out_n = n_start + n_idx
    # position in the padded input tensor for this output
    x_pos = out_n * stride - padding  # (BLOCK_N,)
    padded_len = length + pad_left + pad_right

    ic_idx = tl.arange(0, BLOCK_IC)
    ic_mask = (ic_idx < in_channels)[:, None]  # (BLOCK_IC, 1)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for oc in range(out_channels):
        for k in range(kernel_size):
            w_val = tl.load(w_ptr + oc * in_channels * kernel_size + k)
            pos = x_pos + k * dilation            # (BLOCK_N,)
            orig_pos = pos - pad_left             # (BLOCK_N,)
            in_bounds = ((orig_pos >= 0) & (orig_pos < length))[None, :]  # (1, BLOCK_N)
            # 2D index: (BLOCK_IC, BLOCK_N)
            idx = ic_idx[:, None] * length + orig_pos[None, :]
            valid = in_bounds & ic_mask & n_mask
            x_val = tl.load(
                x_ptr + pid_b * in_channels * length + idx,
                mask=valid,
                other=0.0,
            )
            # padded region: pos within padded range but orig out of [0,length)
            pad_region = ((pos >= 0) & (pos < padded_len))[None, :] & (~in_bounds)
            x_val = tl.where(pad_region & ic_mask & n_mask, pad_value, x_val)
            acc += tl.sum(x_val * w_val, axis=0)
        b_val = tl.load(b_ptr + oc)
        acc += b_val

    tl.store(
        out_ptr + pid_b * out_channels * out_length
        + tl.arange(0, BLOCK_N) * out_length
        + out_n,
        acc,
        mask=(n_idx < out_length),
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_value, padding_length):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.pad = nn.ConstantPad1d(padding_length, pad_value)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.pad_value = pad_value
        self.pad_left = padding_length[0]
        self.pad_right = padding_length[1]
        self.length = 64
        padded_len = self.length + self.pad_left + self.pad_right
        self.out_length = (padded_len - (kernel_size - 1) * dilation - 1) // stride + 1

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, self.out_channels, self.out_length), device=x.device, dtype=torch.float32)
        w = self.conv.weight
        b = self.conv.bias
        BLOCK_N = 32
        BLOCK_IC = 16
        grid = (triton.cdiv(self.out_length, BLOCK_N), batch)
        _conv1d_kernel[grid](
            x, w, b, out,
            self.in_channels, self.out_channels, self.length,
            self.kernel_size, self.stride, self.padding, self.dilation,
            self.pad_left, self.pad_right, self.pad_value,
            self.out_length,
            BLOCK_N=BLOCK_N, BLOCK_IC=BLOCK_IC,
        )
        return out
