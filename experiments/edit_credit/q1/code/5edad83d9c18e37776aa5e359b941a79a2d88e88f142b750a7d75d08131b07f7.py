import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    Hout, Wout,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    nout = C * Hout * Wout

    offs = tl.arange(0, BLOCK)
    mask = offs < nout

    co = (offs // (Hout * Wout))[:, None]
    ro = offs % (Hout * Wout)
    ho = (ro // Wout)[:, None]
    wo = (ro % Wout)[:, None]

    kh = tl.arange(0, K)[:, None]
    kw = tl.arange(0, K)[None, :]

    ih = (ho * S) - P + kh
    iw = (wo * S) - P + kw

    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    xflat = ((b * C + co) * H + ih) * W + iw
    vals = tl.load(x_ptr + xflat, mask=valid, other=0.0)

    # fold (K, K) into [0, K*K), matching unfold's column-major kernel layout
    lin = (kw * K + kh)[:, :, None]
    kk = offs[None, None, :]
    vals = tl.where(lin == kk, vals, 0.0)
    out = tl.sum(vals, 1)
    out = tl.sum(out, 0)

    tl.store(out_ptr + (b * nout + offs), out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        B, C, H, W = input_tensor.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Hout = (H + 2 * P - K) // S + 1
        Wout = (W + 2 * P - K) // S + 1
        nout = C * Hout * Wout
        out = torch.empty((B, nout, K * K), dtype=input_tensor.dtype,
                          device=input_tensor.device)

        BLOCK = triton.next_power_of_2(nout)
        _unfold_kernel[(B,)](
            input_tensor, out,
            C, H, W, Hout, Wout, K, S, P,
            BLOCK=BLOCK,
        )
        return out
