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
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    nout = C * Hout * Wout

    co = k // (Hout * Wout)
    ro = k % (Hout * Wout)
    ho = ro // Wout
    wo = ro % Wout

    top = ho * S - P
    left = wo * S - P
    rowb = (b * C + co) * H

    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for j in tl.static_range(K * K):
        kh = j // K
        kw = j % K
        ih = top + kh
        iw = left + kw
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        addr = (rowb + ih) * W + iw
        v = tl.load(x_ptr + addr, mask=valid, other=0.0)
        acc += tl.where(valid, v, 0.0)

    tl.store(out_ptr + (b * nout + k), acc)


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

        _unfold_kernel[(B, nout)](
            input_tensor, out,
            C, H, W, Hout, Wout, K, S, P,
        )
        return out
