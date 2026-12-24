import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    x_stride_n, x_stride_c, x_stride_h, x_stride_w,
    out_stride_n, out_stride_c, out_stride_oh, out_stride_ow,
    BLOCK_PH: tl.constexpr,
    BLOCK_PW: tl.constexpr,
):
    pid = tl.program_id(0)

    ow = pid % OW
    oh = (pid // OW) % OH
    c = (pid // (OW * OH)) % C
    n = pid // (OW * OH * C)

    start_h = (oh * H) // OH
    end_h = ((oh + 1) * H + OH - 1) // OH
    start_w = (ow * W) // OW
    end_w = ((ow + 1) * W + OW - 1) // OW

    pool_h = end_h - start_h
    pool_w = end_w - start_w

    base_ptr = x_ptr + n * x_stride_n + c * x_stride_c

    ih_offsets = tl.arange(0, BLOCK_PH)
    iw_offsets = tl.arange(0, BLOCK_PW)

    ih_mask = ih_offsets < pool_h
    iw_mask = iw_offsets < pool_w

    ptrs_2d = base_ptr + (start_h + ih_offsets)[:, None] * x_stride_h + (start_w + iw_offsets)[None, :] * x_stride_w
    mask_2d = ih_mask[:, None] & iw_mask[None, :]

    vals = tl.load(ptrs_2d, mask=mask_2d, other=0.0)
    total_sum = tl.sum(vals)
    total_count = pool_h * pool_w

    avg = total_sum / total_count
    result = tl.sigmoid(avg)

    out_idx = n * out_stride_n + c * out_stride_c + oh * out_stride_oh + ow * out_stride_ow
    tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = self.out_features
        OW = self.out_features

        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        x_stride_n = C * H * W
        x_stride_c = H * W
        x_stride_h = W
        x_stride_w = 1

        out_stride_n = C * OH * OW
        out_stride_c = OH * OW
        out_stride_oh = OW
        out_stride_ow = 1

        total_programs = N * C * OH * OW

        # Determine max pool size
        max_pool_h = (H + OH - 1) // OH
        max_pool_w = (W + OW - 1) // OW
        # Round up to power of 2 for tl.arange
        BLOCK_PH = triton.next_power_of_2(max_pool_h)
        BLOCK_PW = triton.next_power_of_2(max_pool_w)

        _adaptive_avg_pool2d_sigmoid_kernel[(total_programs,)](
            x, out,
            N, C, H, W, OH, OW,
            x_stride_n, x_stride_c, x_stride_h, x_stride_w,
            out_stride_n, out_stride_c, out_stride_oh, out_stride_ow,
            BLOCK_PH=BLOCK_PH,
            BLOCK_PW=BLOCK_PW,
        )

        return out
