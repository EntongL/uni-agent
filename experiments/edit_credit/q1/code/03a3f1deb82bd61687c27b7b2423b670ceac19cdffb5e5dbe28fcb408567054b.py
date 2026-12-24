import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    x_ptr, out_ptr,
    C, L,
    OL,
    KS, S, P,
    BLOCK_L: tl.constexpr,
    KS_P2: tl.constexpr,
):
    # Each program handles one (b, c) row and loops over output columns.
    b = tl.program_id(0)
    c = tl.program_id(1)

    row_in = x_ptr + (b * C + c) * L
    row_out = out_ptr + (b * C + c) * OL

    tap = tl.arange(0, KS_P2)
    tap_valid = tap < KS  # mask off padded taps

    for o0 in range(0, OL, BLOCK_L):
        o = o0 + tl.arange(0, BLOCK_L)
        o_mask = o < OL

        # window input start for each output col
        win_start = o * S - P  # [BLOCK_L]

        idx = win_start[:, None] + tap[None, :]  # [BLOCK_L, KS_P2]
        idx_mask = o_mask[:, None] & tap_valid[None, :] & (idx >= 0) & (idx < L)

        raw = tl.load(row_in + idx, mask=idx_mask, other=0.0)
        vals = tl.rsqrt(tl.abs(raw) + 1e-5)
        # zero out invalid (padded / out-of-bounds) taps so they add 0 to the sum
        vals = tl.where(idx_mask, vals, 0.0)

        # NPU AvgPool1d golden divides by the full kernel width (count_include_pad
        # semantics): padded taps contribute 0 to the numerator but still count.
        acc = tl.sum(vals, axis=1)
        res = acc / KS

        tl.store(row_out + o, res, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        KS = self.kernel_size
        S = self.stride
        P = self.padding
        OL = (L + 2 * P - KS) // S + 1
        out = torch.empty((B, C, OL), device=x.device, dtype=x.dtype)

        BLOCK_L = 32
        KS_P2 = triton.next_power_of_2(KS)
        grid = (B, C)
        _rsqrt_avgpool1d_kernel[grid](
            x, out,
            C, L,
            OL,
            KS, S, P,
            BLOCK_L=BLOCK_L,
            KS_P2=KS_P2,
        )
        return out
