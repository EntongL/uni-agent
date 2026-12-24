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
    kmask = offs < nout

    # per-(c, ho, wo) window top-left corner in the input plane
    co = (offs // (Hout * Wout))[:, None]
    ro = offs % (Hout * Wout)
    ho = (ro // Wout)[:, None]
    wo = (ro % Wout)[:, None]
    base = ((b * C + co) * H + (ho * S - P)) * W + (wo * S - P)  # (BLOCK, 1)

    # build the padded (BLOCK, BLOCK) index matrix; col j is kernel element j
    kh = (tl.arange(0, BLOCK) // K)[:, None]
    kw = (tl.arange(0, BLOCK) % K)[None, :]
    lin = kw * K + kh                       # (1, BLOCK) -> (BLOCK, BLOCK)
    valid = lin < (K * K)                   # (BLOCK, BLOCK)
    inb = (base + (kh + kw)[:, :, None]) & valid[:, :, None]  # (BLOCK, BLOCK, 1)

    vals = tl.load(x_ptr + inb, mask=valid[:, :, None], other=0.0)  # (BLOCK, BLOCK, 1)

    # scatter each kernel element into its column, then sum down the window axis
    vals = tl.gather(vals, inb, axis=1)
    vals = tl.where(valid[:, :, None], vals, 0.0)
    out = tl.sum(vals, 1)
    out = tl.sum(out, 0)

    tl.store(out_ptr + (b * nout + offs), out, mask=kmask)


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
