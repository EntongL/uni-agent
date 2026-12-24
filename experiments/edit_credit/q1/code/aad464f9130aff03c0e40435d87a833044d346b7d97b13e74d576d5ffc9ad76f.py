import torch
from torch import nn
import triton
import triton.language as tl


# Reference forward:
#   for module in self.module_dict.values():
#       x = torch.roll(x, shifts=self.shift, dims=(1, 2))
#   return x
# Modules never consume x, so this is torch.roll applied len(module_dict) times.
# torch.roll(x, shifts=s, dims=d) with positive s: out[i] = in[(i - s) % D].
# Repeating N times with per-pass shift vector equals one roll with shift N*s.
#
# Tensor layout from get_inputs: (N, C, H, W) = (1, 3, 224, 224), float32.
# dims=(1,2) => tensor axes 1 (C) and 2 (H). shifts=(s1, s2) map to (C, H).
# Effective (already N-fold) shifts: eC on C axis, eH on H axis.
# out[n, c, h, w] = in[n, (c - eC) % C, (h - eH) % H, w]
# Reduce eC %= C, eH %= H host-side so kernel sees small nonnegative-ish values;
# kernel still guards the (idx - e) % D with a positive-mod helper.


@triton.jit
def _pmod(a, m):
    # positive modular reduction for possibly-negative integer a
    r = a % m
    r = tl.where(r < 0, r + m, r)
    return r


@triton.jit
def _roll_ch_kernel(
    X, Y,
    C, H, W,
    eC, eH,
    BLOCK_W: tl.constexpr,
):
    nN = tl.num_programs(0)  # not used directly; N folded via 3D grid below
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    src_c = _pmod(pid_c - eC, C)
    src_h = _pmod(pid_h - eH, H)

    src_base = ((pid_n * C + src_c) * H + src_h) * W
    dst_base = ((pid_n * C + pid_c) * H + pid_h) * W

    for wb in tl.range(0, W, BLOCK_W):
        w_off = wb + tl.arange(0, BLOCK_W)
        mask = w_off < W
        val = tl.load(X + src_base + w_off, mask=mask)
        tl.store(Y + dst_base + w_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        n = len(input_modules)
        s1, s2 = self.shift
        # keep reduced, python ints (kernel params must be scalars)
        self._n = n
        self._s1 = int(s1)
        self._s2 = int(s2)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        eC = (self._n * self._s1) % C
        eH = (self._n * self._s2) % H

        BLOCK_W = 32
        # grid (N, C, H); each program loops W tiles. N*C*H = 1*3*224 = 672 < 65535.
        _roll_ch_kernel[(N, C, H)](
            x, out,
            C, H, W,
            eC, eH,
            BLOCK_W=BLOCK_W,
        )
        return out
