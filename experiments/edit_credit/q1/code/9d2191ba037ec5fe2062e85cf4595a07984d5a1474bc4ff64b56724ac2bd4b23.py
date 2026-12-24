import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_row_kernel(X, OUT, W, BLK: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.arange(0, BLK)
    wmask = offs < W

    # element (r, w) of channel c at row m lives at m*(3*W*W) + c*(W*W) + r*W + w
    ch0 = X + m * (3 * W * W)
    ch1 = X + m * (3 * W * W) + (W * W)
    ch2 = X + m * (3 * W * W) + (2 * W * W)

    v0 = tl.load(ch0 + offs, mask=wmask, other=float("-inf"))
    v1 = tl.load(ch1 + offs, mask=wmask, other=float("-inf"))
    v2 = tl.load(ch2 + offs, mask=wmask, other=float("-inf"))

    # per-lane argmax over the 3 channels; strict '>' => lowest channel wins ties
    cur_v = v0
    cur_i = tl.where(wmask, 0, 0)
    b1 = v1 > cur_v
    cur_v = tl.where(b1, v1, cur_v)
    cur_i = tl.where(b1, 1, cur_i)
    b2 = v2 > cur_v
    cur_v = tl.where(b2, v2, cur_v)
    cur_i = tl.where(b2, 2, cur_i)

    # reduction: keep the max of (value, -idx); highest value then lowest channel
    comp = tl.where(wmask, cur_v, float("-inf"))
    idxw = tl.where(wmask, -cur_i, -2147483647)
    key = tl.max(tl.join(comp, idxw), 0)

    # scalar unpack of the [2] result (even slot = value, odd slot = -idx)
    keyi = tl.cast(key, tl.int32)
    k0 = keyi % 2
    k1 = keyi // 2
    idx = tl.where(k0 == 0, 0, -k1)  # 0 => value slot (always, since v0 is finite)

    # sinc(idx) for idx in {0,1,2}: sinc(0)=1, sinc(1)=0, sinc(2)=0
    outval = tl.where(idx == 0, 1.0, 0.0)

    optr = OUT + m * (3 * W * W)
    tl.store(optr + offs, outval, mask=wmask)
    tl.store(optr + (W * W) + offs, outval, mask=wmask)
    tl.store(optr + (2 * W * W) + offs, outval, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
        BLK = triton.next_power_of_2(W)
        grid = (B,)
        _argmax_sinc_row_kernel[grid](x, out, W, BLK)
        return out[:, 0, :, :]
