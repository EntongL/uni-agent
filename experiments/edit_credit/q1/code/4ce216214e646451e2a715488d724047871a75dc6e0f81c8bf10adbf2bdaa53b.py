import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, O,
    D0, D1, D2,
    R2: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
):
    # out[i] = x[i // D0]  for i in [0, R*D0*R2)  (clone + repeat_interleave dim0)
    # source row r_src = i // D0,  repeated index k = i % D0
    i = tl.program_id(0)
    d2b = tl.program_id(1)
    d3b = tl.program_id(2)

    r_src = i // D0
    k = i % D0
    i_out = r_src * R2 + k

    offs_d2 = d2b * B2 + tl.arange(0, B2)
    offs_d3 = d3b * B3 + tl.arange(0, B3)
    mask = (offs_d2[:, None] < D1) & (offs_d3[None, :] < D2)

    in_idx = r_src * (D1 * D2) + offs_d2[:, None] * D2 + offs_d3[None, :]
    out_idx = i_out * (D1 * D2) + offs_d2[:, None] * D2 + offs_d3[None, :]

    val = tl.load(X + in_idx, mask=mask)
    tl.store(O + out_idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R2 = self.repeat_times
        x = x.contiguous()
        R, D0, D1, D2 = x.shape
        out = torch.empty((R * R2, D0, D1, D2), device=x.device, dtype=x.dtype)

        B2 = 16
        B3 = 64
        num_d2b = (D1 + B2 - 1) // B2
        num_d3b = (D2 + B3 - 1) // B3
        grid = (R * D0 * R2, num_d2b, num_d3b)
        _repeat_interleave_kernel[grid](
            x, out, D0, D1, D2,
            R2=R2, B2=B2, B3=B3,
        )
        return out
