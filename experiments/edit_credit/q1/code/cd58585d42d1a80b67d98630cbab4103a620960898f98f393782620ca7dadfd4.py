import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_2d_kernel(X, Y,
                        pad_left, pad_top,
                        H, W,  # input height, width
                        TILE_W: tl.constexpr, TILE_H: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    out_h = H + 2 * pad_top
    out_w = W + 2 * pad_left

    h_idx = pid_h * TILE_H + tl.arange(0, TILE_H)
    w_idx = pid_w * TILE_W + tl.arange(0, TILE_W)

    # source coordinates (can be negative -> padding region)
    sh = h_idx - pad_top
    sw = w_idx - pad_left

    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    valid = valid_h[:, None] & valid_w[None, :]

    in_base = X + pid_bc * H * W
    raw = tl.load(in_base + sh[:, None] * W + sw[None, :],
                  mask=valid, other=0.0)
    # sign(x): x>0 -> 1, x<0 -> -1, x==0 -> 0
    sgn = (raw > 0).to(raw.dtype) - (raw < 0).to(raw.dtype)
    val = tl.where(valid, sgn, 0.0)

    out_base = Y + pid_bc * out_h * out_w
    dst = out_base + h_idx[:, None] * out_w + w_idx[None, :]
    tl.store(dst, val, mask=(h_idx[:, None] < out_h) & (w_idx[None, :] < out_w))


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # F.pad(x, value) with value=(top, bottom, left, right) for a 4D tensor.
        self.pad_top = int(value[0])
        self.pad_bottom = int(value[1])
        self.pad_left = int(value[2])
        self.pad_right = int(value[3])

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_top + self.pad_bottom
        out_w = W + self.pad_left + self.pad_right
        y = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        TILE_W = 32
        TILE_H = 4
        grid = (B * C,
                triton.cdiv(out_h, TILE_H),
                triton.cdiv(out_w, TILE_W))
        _pad_sign_2d_kernel[grid](
            x, y,
            self.pad_left, self.pad_top,
            H, W,
            TILE_W=TILE_W, TILE_H=TILE_H,
        )
        return y


if __name__ == "__main__":
    import torch.nn.functional as F

    def ref(x, value):
        x = F.pad(x, value)
        x = torch.sign(x)
        return x

    def check(shape, value, dtype):
        x = torch.randn(*shape, dtype=dtype)
        m = ModelNew(value)
        out = m(x)
        e = ref(x, value)
        ok = torch.allclose(out, e)
        print(shape, value, dtype, ok, out.shape, e.shape)
        return ok

    allok = True
    for shape in [(32, 64, 128, 128), (2, 3, 5, 7), (1, 1, 4, 4), (3, 2, 6, 5), (2, 2, 1, 1)]:
        for value in [(1, 2, 1, 2), (0, 0, 0, 0), (2, 3, 4, 5), (1, 1, 1, 1)]:
            allok = allok and check(shape, value, torch.float32)
    # sign(0)/sign(+x)/sign(-x) semantics
    x = torch.zeros(2, 2, 3, 3)
    x[0, 0, 0, 0] = 1.0
    x[0, 0, 0, 1] = -1.0
    m = ModelNew((1, 1, 1, 1))
    out = m(x)
    e = ref(x, (1, 1, 1, 1))
    allok = allok and torch.allclose(out, e)
    print("zero-sign ok", torch.allclose(out, e))
    print("ALL", allok)
