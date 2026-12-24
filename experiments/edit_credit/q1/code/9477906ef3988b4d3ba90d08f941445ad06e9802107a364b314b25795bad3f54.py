import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr,
                     S, T, M,
                     s1, s2,
                     BLOCK_M: tl.constexpr):
    # x: (B, S, T, M)  out: (B, S, T, M)
    # Per-dimension roll then sin.  dim1 (S) uses shift s1, dim2 (T) uses s2:
    #   out[b, i, j, k] = sin( x[b, (i + s1) mod S, (j + s2) mod T, k] )
    # (torch_npu.roll applies the shift in the opposite direction to the
    # documented torch.roll; for shifts (1, -1) this is (+1, -1).)
    # Each program handles one full output row (b, i, j) covering M elements.
    # Scalar // and % on Python ints perform the per-dimension wrap.
    row = tl.program_id(0)
    b = row // (S * T)
    rem = row - b * (S * T)
    i = rem // T
    j = rem - i * T

    si = (i + s1) % S
    sj = (j + s2) % T

    k = tl.arange(0, BLOCK_M)
    src_row = (b * S + si) * T + sj
    x = tl.load(x_ptr + src_row * M + k)

    out_row = (b * S + i) * T + j
    tl.store(out_ptr + out_row * M + k, tl.sin(x))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, S, T, M = x.shape
        s1 = int(shift_amount[0])
        s2 = int(shift_amount[1])

        out = torch.empty_like(x)
        grid = (B * S * T,)
        _roll_sin_kernel[grid](x, out, S, T, M, s1 % S, s2 % T,
                               BLOCK_M=triton.next_power_of_2(M))
        return out
