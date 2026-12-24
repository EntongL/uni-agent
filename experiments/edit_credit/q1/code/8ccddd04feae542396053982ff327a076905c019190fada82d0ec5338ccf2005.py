import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    X_ptr, OUT_ptr,
    N, C, H_in, W_in, H_out, W_out,
    h_step, w_step,
    MAX_H_COUNT: tl.constexpr,
    MAX_W_COUNT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # Input spatial boundaries for this output pixel
    h_start = (pid_oh * H_in) // H_out
    h_end = ((pid_oh + 1) * H_in) // H_out
    w_start = (pid_ow * W_in) // W_out
    w_end = ((pid_ow + 1) * W_in) // W_out

    h_count = h_end - h_start
    w_count = w_end - w_start

    base = X_ptr + pid_n * (C * H_in * W_in) + pid_c * (H_in * W_in)

    # Scalar accumulation over pooling region
    s = tl.zeros((), dtype=tl.float32)
    for dh in tl.range(0, MAX_H_COUNT):
        for dw in tl.range(0, MAX_W_COUNT):
            ih = h_start + dh
            iw = w_start + dw
            mask = (dh < h_count) & (dw < w_count)
            val = tl.load(base + ih * W_in + iw, mask=mask, other=0.0)
            s += val.to(tl.float32)

    avg = s / (h_count * w_count).to(tl.float32)
    # sigmoid
    res = tl.sigmoid(avg)

    out_idx = pid_n * (C * H_out * W_out) + pid_c * (H_out * W_out) + pid_oh * W_out + pid_ow
    tl.store(OUT_ptr + out_idx, res.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        if isinstance(self.out_features, int):
            H_out = self.out_features
            W_out = self.out_features
        else:
            H_out, W_out = self.out_features

        x_contig = x.contiguous()
        out = torch.empty((N, C, H_out, W_out), dtype=x_contig.dtype, device=x_contig.device)

        # Compute max pooling region size
        h_step = H_in // H_out if H_in % H_out == 0 else (H_in - 1) // (H_out - 1) + 1
        w_step = W_in // W_out if W_in % W_out == 0 else (W_in - 1) // (W_out - 1) + 1

        # Max number of input pixels in any pooling region
        max_h_count = triton.next_power_of_2(min(h_step + 1, (H_in + H_out - 1) // H_out))
        max_w_count = triton.next_power_of_2(min(w_step + 1, (W_in + W_out - 1) // W_out))

        # Ensure at least 1
        max_h_count = max(max_h_count, 1)
        max_w_count = max(max_w_count, 1)

        grid = (N, C, H_out, W_out)
        _adaptive_avgpool2d_sigmoid_kernel[grid](
            x_contig, out,
            N, C, H_in, W_in, H_out, W_out,
            h_step, w_step,
            MAX_H_COUNT=max_h_count,
            MAX_W_COUNT=max_w_count,
        )
        return out
