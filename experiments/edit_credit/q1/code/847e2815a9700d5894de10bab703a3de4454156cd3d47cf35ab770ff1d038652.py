import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    X_ptr, OUT_ptr,
    N, C, H, W, OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # Decompose pid into (n, c, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # Compute input spatial range for this output pixel (adaptive avg pool formula)
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    h_count = h_end - h_start
    w_count = w_end - w_start
    total_count = h_count * w_count

    base_ptr = X_ptr + n * (C * H * W) + c * (H * W)

    # We need to sum over h_count rows, each with w_count elements
    # Use a loop over h, loading w elements each iteration
    w_offsets = tl.arange(0, BLOCK_SIZE)
    w_mask = w_offsets < w_count

    acc = tl.zeros((BLOCK_SIZE,), dtype=X_ptr.dtype.element_ty)
    for hi in range(0, h_count):
        row_ptr = base_ptr + (h_start + hi) * W + w_start
        vals = tl.load(row_ptr + w_offsets, mask=w_mask, other=0.0)
        acc += vals

    total = tl.sum(acc)
    avg = total / total_count.to(X_ptr.dtype.element_ty)
    sig = 1.0 / (1.0 + tl.exp(-avg))

    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(OUT_ptr + out_idx, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_h = out_features[0] if isinstance(out_features, (tuple, list)) else out_features
        self.out_w = out_features[1] if isinstance(out_features, (tuple, list)) else out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = self.out_h
        OW = self.out_w

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total_out = N * C * OH * OW

        # Max w block size for any output pixel
        max_w_block = (W + OW - 1) // OW
        BLOCK_SIZE = triton.next_power_of_2(max_w_block)

        _adaptive_avgpool2d_sigmoid_kernel[(total_out,)](
            x, out,
            N, C, H, W, OH, OW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
