import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    B, S, H, H2,
    pad_left, pad_value,
    BLOCK: tl.constexpr,
):
    # Each program handles one row (b, s) of the padded output (length H2).
    # The padded row is duplicated into both halves of the stacked output.
    row = tl.program_id(0)
    b = row // S
    s = row - b * S

    cols = tl.arange(0, BLOCK)
    out_mask = cols < H2
    src = cols - pad_left
    in_mask = (src >= 0) & (src < H)

    xval = tl.load(x_ptr + (b * S + s) * H + src, mask=in_mask, other=0.0)
    val = tl.where(in_mask, xval, pad_value)

    base = (b * S + s) * H2 + cols
    tl.store(out_ptr + base, val, mask=out_mask)
    tl.store(out_ptr + B * S * H2 + base, val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        H2 = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, H2), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(H2)
        grid = (B * S,)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, H2,
            self.pad_left, self.pad_value,
            BLOCK=BLOCK,
        )
        return out


if __name__ == "__main__":
    pad_left, pad_right = 1, 2
    batch_size, seq_length, height = 2, 200, 80
    ref = Model(pad_left, pad_right)
    new = ModelNew(pad_left, pad_right)
    x = torch.randn(batch_size, seq_length, height)
    r1 = ref(x)
    r2 = new(x)
    print("shapes", r1.shape, r2.shape)
    print("max diff", (r1 - r2).abs().max().item())
