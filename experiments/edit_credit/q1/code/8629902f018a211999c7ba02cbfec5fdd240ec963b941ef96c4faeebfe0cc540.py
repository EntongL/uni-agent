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
    pid = tl.program_id(0)
    nout = C * Hout * Wout

    offs = tl.arange(0, BLOCK)
    mask = offs < nout

    b = pid
    k = offs
    co = k // (Hout * Wout)
    ro = k % (Hout * Wout)
    ho = ro // Wout
    wo = ro % Wout

    kh = tl.arange(0, K)
    kw = tl.arange(0, K)

    ih = (ho * S) - P + kh[:, None]
    iw = (wo * S) - P + kw[None, :]

    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    xflat = ((b * C + co) * H + ih) * W + iw
    xflat = tl.broadcast_to(xflat, (K, K))
    valid = tl.broadcast_to(valid, (K, K))

    vals = tl.load(x_ptr + xflat, mask=valid, other=0.0)

    # fold (K, K) into [0, K*K), matching unfold's column-major kernel layout
    lin = kw * K + kh
    vals = tl.where(lin == k[None, None], vals, 0.0)
    out = tl.sum(vals, 0)

    tl.store(out_ptr + (b * nout + k), out, mask=mask)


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
