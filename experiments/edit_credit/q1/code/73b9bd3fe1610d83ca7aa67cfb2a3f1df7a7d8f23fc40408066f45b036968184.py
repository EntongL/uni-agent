import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    x_stride_n, x_stride_c, x_stride_h, x_stride_w,
    out_stride_n, out_stride_c, out_stride_oh, out_stride_ow,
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

    base_ptr = x_ptr + n * x_stride_n + c * x_stride_c

    total = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    count = tl.zeros([1], dtype=tl.float32)

    for ih in tl.range(start_h, end_h):
        for iw in tl.range(start_w, end_w):
            val = tl.load(base_ptr + ih * x_stride_h + iw * x_stride_w)
            total += val
            count += 1.0

    avg = total / count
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

        _adaptive_avg_pool2d_sigmoid_kernel[(total_programs,)](
            x, out,
            N, C, H, W, OH, OW,
            x_stride_n, x_stride_c, x_stride_h, x_stride_w,
            out_stride_n, out_stride_c, out_stride_oh, out_stride_ow,
        )

        return out
