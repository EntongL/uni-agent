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
    total = N * C * OUT_W
    for start in range(pid, total, tl.num_programs(0)):
        b = start // (C * OUT_W)
        rem = start % (C * OUT_W)
        c = rem // OUT_W
        ow = rem % OUT_W

        in_start = ow * S - P
        base = b * stride_xb + c * stride_xc
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        count = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in range(0, K):
            pos = in_start + k
            mask = (pos >= 0) & (pos < W)
            vals = tl.load(x_ptr + base + pos * stride_xw, mask=mask, other=0.0)
            s = tl.sin(vals)
            acc += tl.where(mask, s, 0.0)
            count += tl.where(mask, 1.0, 0.0)

        avg = acc / count
        res = avg / div_factor
        obase = b * stride_ob + c * stride_oc
        tl.store(out_ptr + obase + ow * stride_ow, res.to(out_ptr.dtype.element_ty),
                 mask=tl.arange(0, BLOCK) < 1)


@triton.jit
def _sin_avgpool1d_kernel_vec(
    x_ptr, out_ptr,
    stride_xb, stride_xc, stride_xw,
    stride_ob, stride_oc, stride_ow,
    N, C, W, OUT_W,
    K, S, P,
    div_factor,
    BLOCK: tl.constexpr,
):
    # One program handles one (b, c, ow). Width is small so use scalar path.
    pid = tl.program_id(0)
    total = N * C * OUT_W
    for start in range(pid, total, tl.num_programs(0)):
        b = start // (C * OUT_W)
        rem = start % (C * OUT_W)
        c = rem // OUT_W
        ow = rem % OUT_W

        in_start = ow * S - P
        base = b * stride_xb + c * stride_xc
        acc = 0.0
        count = 0.0
        for k in range(0, K):
            pos = in_start + k
            mask = (pos >= 0) & (pos < W)
            vals = tl.load(x_ptr + base + pos * stride_xw, mask=mask, other=0.0)
            s = tl.sin(vals)
            acc += tl.where(mask, s, 0.0)
            count += tl.where(mask, 1.0, 0.0)

        avg = acc / count
        res = avg / div_factor
        obase = b * stride_ob + c * stride_oc
        tl.store(out_ptr + obase + ow * stride_ow, res.to(out_ptr.dtype.element_ty))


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

        grid = 256
        _sin_avgpool1d_kernel_vec[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            N, C, W, OUT_W,
            K, S, P,
            self.div_factor,
            BLOCK=1,
        )
        return out
