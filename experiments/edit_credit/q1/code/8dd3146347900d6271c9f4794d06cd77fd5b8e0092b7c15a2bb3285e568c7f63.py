import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_stack_elem_kernel(
    Xp, Outp,
    B, S1, S2, S3,
    dim,
):
    # 3D grid (r, i, j); loop over k scalar inside. All ops scalar (0-d).
    r = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    s1 = S1
    s2 = S2
    s3 = S3

    b = r % B
    d = r % 3

    for k in tl.range(0, s3):
        g = i
        if d == 1:
            g = j
        if d == 2:
            g = k

        acc = 0.0
        if dim == 0:
            for a0 in tl.range(0, b + 1):
                acc += tl.load(Xp + ((a0 * s1 + i) * s2 + j) * s3 + k)
        elif dim == 1:
            for a1 in tl.range(0, i + 1):
                acc += tl.load(Xp + ((b * s1 + a1) * s2 + j) * s3 + k)
        elif dim == 2:
            for a2 in tl.range(0, j + 1):
                acc += tl.load(Xp + ((b * s1 + i) * s2 + a2) * s3 + k)
        else:
            for a3 in tl.range(0, k + 1):
                acc += tl.load(Xp + ((b * s1 + i) * s2 + j) * s3 + a3)

        val = acc + g
        oaddr = ((r * s1 + i) * s2 + j) * s3 + k
        tl.store(Outp + oaddr, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        B = shape[0]
        s1 = shape[1]
        s2 = shape[2]
        s3 = shape[3]
        dim = self.dim

        OD0 = max(B, 3)

        x = x.contiguous()
        out = torch.empty((OD0, s1, s2, s3), dtype=x.dtype, device=x.device)

        grid = (OD0, s1, s2)
        _cumsum_stack_elem_kernel[grid](
            x, out, B, s1, s2, s3, dim,
        )
        return out
