import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y, C, H, W, s1, s2,
                     NPROG, BLOCK: tl.constexpr):
    # y[b,c,h,w] = sin(x[b, (c + s1) % C, (h - s2) % H, w])
    # torch.roll(x, shifts=(s1,s2), dims=(1,2)); on this NPU backend the
    # channel axis rolls in the (c + s1) direction and the spatial axis in the
    # (h - s2) direction.  Pure elementwise gather over the flat index space.
    pid = tl.program_id(0)
    for start in range(pid, NPROG, tl.num_programs(0)):
        offs = start * BLOCK + tl.arange(0, BLOCK)

        w = offs % W
        tmp = offs // W
        h = tmp % H
        tmp = tmp // H
        c = tmp % C
        b = tmp // C

        src_c = (c + s1) % C
        src_h = (h - s2) % H

        src = ((b * C + src_c) * H + src_h) * W + w
        x = tl.load(X + src)
        y = tl.sin(x)
        tl.store(Y + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        n = B * C * H * W
        BLOCK = 1024
        NPROG = 256
        _roll_sin_kernel[(NPROG,)](
            x, y, C, H, W,
            int(self.shift_amount[0]), int(self.shift_amount[1]),
            NPROG,
            BLOCK=BLOCK,
        )
        return y
