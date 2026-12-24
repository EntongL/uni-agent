import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr, out_ptr,
    stride_xb, stride_xc, stride_xw,
    stride_ob, stride_oc, stride_ow,
    N, C, W, OUT_W,
    K, S, P,
    div_factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one output channel-row (b, c) and tiles over OUT_W.
    total = N * C
    for row in range(pid, total, tl.num_programs(0)):
        b = row // C
        c = row % C
        xb = b * stride_xb + c * stride_xc
        ob = b * stride_ob + c * stride_oc

        for ow_start in range(0, OUT_W, BLOCK):
            ow = ow_start + tl.arange(0, BLOCK)
            ow_mask = ow < OUT_W
            in_start = ow * S - P
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            count = tl.zeros((BLOCK,), dtype=tl.float32)
            for k in range(0, K):
                pos = in_start + k
                m = (pos >= 0) & (pos < W) & ow_mask
                vals = tl.load(x_ptr + xb + pos * stride_xw, mask=m, other=0.0)
                s = tl.sin(vals)
                acc += tl.where(m, s, 0.0)
                count += tl.where(m, 1.0, 0.0)
            avg = acc / count
            res = avg / div_factor
            tl.store(out_ptr + ob + ow * stride_ow,
                     res.to(out_ptr.dtype.element_ty), mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        N, C, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OUT_W = (W + 2 * P - K) // S + 1

        out = torch.empty((N, C, OUT_W), device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (256,)
        _sin_avgpool1d_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            N, C, W, OUT_W,
            K, S, P,
            self.div_factor,
            BLOCK=BLOCK,
        )
        return out
