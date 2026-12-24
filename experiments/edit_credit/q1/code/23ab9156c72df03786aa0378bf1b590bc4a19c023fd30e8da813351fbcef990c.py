import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    B, S, H, H2,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)          # b * S + s
    col = tl.program_id(1)          # 0 .. H2-1

    b = row // S
    s = row - b * S
    src = col - pad_left

    inb = (src >= 0) & (src < H)
    xval = tl.load(x_ptr + (b * S + s) * H + src, mask=inb, other=0.0)
    val = tl.where(inb, xval, pad_value)

    base = ((2 * b + s) * H2 + col)
    tl.store(out_ptr + base, val)
    tl.store(out_ptr + B * S * H2 + base, val)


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
        BLOCK = max(16, triton.next_power_of_2(H2))
        grid = (B * S, H2)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, H2,
            self.pad_left, self.pad_right, self.pad_value,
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
