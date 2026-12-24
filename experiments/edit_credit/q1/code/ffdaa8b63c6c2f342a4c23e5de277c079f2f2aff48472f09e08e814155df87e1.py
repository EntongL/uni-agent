import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(
    conv_out_ptr, add_ptr, result_ptr,
    out_channels, num_features_to_cat, n_out,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    total_ch = out_channels + num_features_to_cat
    b = pid // total_ch
    ch = pid % total_ch

    l_off = tl.arange(0, BLOCK_L)
    l_mask = l_off < n_out

    if ch < out_channels:
        val = tl.load(conv_out_ptr + (b * out_channels + ch) * n_out + l_off,
                      mask=l_mask, other=0.0)
    else:
        val = tl.load(add_ptr + (b * num_features_to_cat + (ch - out_channels)) * n_out + l_off,
                      mask=l_mask, other=0.0)

    tl.store(result_ptr + (b * total_ch + ch) * n_out + l_off, val, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, num_features_to_cat):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.num_features_to_cat = num_features_to_cat

    def forward(self, x, additional_features):
        batch_size, in_channels, length = x.shape
        out_channels = self.conv1d.out_channels
        n_out = (length + 2 * self.conv1d.padding[0] - self.conv1d.kernel_size[0]) // self.conv1d.stride[0] + 1
        total_ch = out_channels + self.num_features_to_cat

        conv_out = F.conv1d(x, self.conv1d.weight, self.conv1d.bias,
                            stride=self.conv1d.stride, padding=self.conv1d.padding)

        result = torch.empty((batch_size, total_ch, n_out),
                             device=x.device, dtype=x.dtype)

        BLOCK_L = 128
        grid_cat = (batch_size * total_ch,)
        _cat_kernel[grid_cat](
            conv_out, additional_features, result,
            out_channels, self.num_features_to_cat, n_out,
            BLOCK_L=BLOCK_L,
        )

        return result
