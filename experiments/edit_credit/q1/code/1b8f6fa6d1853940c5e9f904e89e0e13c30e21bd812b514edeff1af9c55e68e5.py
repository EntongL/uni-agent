import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     xB, xC, xH, xW,
                     pad_t, pad_b, pad_l, pad_r,
                     n,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    out_base_w = pad_r + xW * (pad_b + xH) * (pad_l + xW) * xC
    out_base_t = (pad_t * xW + pad_l) * (pad_b + xH) * (pad_l + xW) * xC
    out_base = out_base_w + out_base_t

    for start in range(pid, n, npg * BLOCK_SIZE):
        off = start + tl.arange(0, BLOCK_SIZE)
        mask = off < n
        idx = tl.where(mask, off, 0)

        # input index: (b, c, h, w)
        w = idx % xW
        tmp = idx // xW
        h = tmp % xH
        tmp = tmp // xH
        c = tmp % xC
        b = tmp // xC

        val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        sgn = (val > 0).to(val.dtype) - (val < 0).to(val.dtype)

        out_off = ((b * xC + c) * xH + h) * xW + w + out_base
        tl.store(out_ptr + out_off, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        OH = H + pt + pb
        OW = W + pl + pr
        out = torch.zeros(B, C, OH, OW, dtype=x.dtype, device=x.device)
        n = B * C * H * W
        BLOCK_SIZE = 256
        grid = (256,)
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            pt, pb, pl, pr,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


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
    # sign(0) check
    x = torch.zeros(2, 2, 3, 3)
    x[0, 0, 0, 0] = 1.0
    x[0, 0, 0, 1] = -1.0
    m = ModelNew((1, 1, 1, 1))
    out = m(x)
    e = ref(x, (1, 1, 1, 1))
    allok = allok and torch.allclose(out, e)
    print("zero-sign ok", torch.allclose(out, e))
    print("ALL", allok)
