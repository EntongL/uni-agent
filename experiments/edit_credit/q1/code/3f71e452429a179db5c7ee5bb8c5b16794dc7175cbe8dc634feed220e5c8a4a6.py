import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_maxpool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    K, P,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one output pixel (oh, ow) for all channels of one batch
    # grid: N * OH * OW
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    n = tmp // OH

    # output value: max over kernel window of isnan
    # window in input: rows [oh - P, oh - P + K), cols [ow - P, ow - P + K)
    # isnan is 0/1; max over window = 1 if any nan in window
    result = tl.zeros([1], dtype=tl.int32)
    for c in range(C):
        base = ((n * C + c) * H) * W
        for ki in range(K):
            ih = oh - P + ki
            if (ih >= 0) & (ih < H):
                for kj in range(K):
                    iw = ow - P + kj
                    if (iw >= 0) & (iw < W):
                        val = tl.load(x_ptr + base + ih * W + iw)
                        is_nan = tl.math.isnan(val)
                        result = tl.maximum(result, is_nan.to(tl.int32))
    out_base = ((n * C) * OH) * OW
    tl.store(out_ptr + out_base + oh * OW + ow, result.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        K = self.kernel_size
        P = self.padding
        OH = (H + 2 * P - K) // 1 + 1
        OW = (W + 2 * P - K) // 1 + 1
        out = torch.empty((N, C, OH, OW), dtype=torch.float32, device=x.device)
        grid = (N * OH * OW,)
        _isnan_maxpool_kernel[grid](
            x, out, N, C, H, W, OH, OW, K, P,
            BLOCK=1,
        )
        return out
