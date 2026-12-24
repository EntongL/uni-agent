import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_rot90_kernel(
    x_ptr, out_ptr,
    sz_ptr, isz_ptr,          # int64 arrays: out sizes, input strides
    osz_ptr,                  # int64 array: out sizes (for coord extraction)
    total,                    # total element count (int32)
    D: tl.constexpr,
    d0: tl.constexpr,
    d1: tl.constexpr,
    kmod: tl.constexpr,
    S0, S1,                   # input sizes along d0, d1
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # For each output linear index, extract output coords and build input linear offset.
    # We process a block; vectorize the mixed-radix extraction across the block elements.
    # r starts as the full linear offset (vector). Process dims from D-1 down to 0.
    r = offs.to(tl.int64)
    in_off = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    po = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    qo = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

    for d in tl.static_range(D - 1, -1, -1):
        # load out size and input stride for dim d (scalar constants via pointer+int)
        so_d = tl.load(osz_ptr + d)            # out size along dim d
        is_d = tl.load(isz_ptr + d)            # input stride along dim d
        oc = r % so_d
        r = r // so_d
        if d == d0:
            po = oc
        elif d == d1:
            qo = oc
        else:
            in_off += oc * is_d

    # map rotation-plane out coords (po along d0-out, qo along d1-out) to in coords
    if kmod == 0:
        pi = po
        qi = qo
    elif kmod == 1:
        pi = qo
        qi = (S1 - 1) - po
    elif kmod == 2:
        pi = (S0 - 1) - po
        qi = (S1 - 1) - qo
    else:  # kmod == 3
        pi = (S0 - 1) - qo
        qi = po

    is_d0 = tl.load(isz_ptr + d0)
    is_d1 = tl.load(isz_ptr + d1)
    in_off = in_off + pi * is_d0 + qi * is_d1

    xv = tl.load(x_ptr + in_off, mask=mask)
    yv = tl.math.expm1(xv)
    tl.store(out_ptr + offs, yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, rotation_dims, rotation_k):
        super().__init__()
        self.rotation_dims = tuple(rotation_dims)
        self.rotation_k = int(rotation_k)

    def forward(self, x):
        x = x.contiguous()
        shape_in = list(x.shape)
        D = x.dim()
        d0, d1 = self.rotation_dims
        kmod = ((self.rotation_k % 4) + 4) % 4
        S0 = shape_in[d0]
        S1 = shape_in[d1]

        # output sizes
        shape_out = list(shape_in)
        if kmod in (1, 3):
            shape_out[d0] = S1
            shape_out[d1] = S0
        # kmod 0,2 keep sizes

        # input strides (contiguous)
        strides_in = []
        st = 1
        for i in range(D - 1, -1, -1):
            strides_in.append(st)
            st *= shape_in[i]
        strides_in = strides_in  # index by dim

        dev = x.device
        total = int(x.numel())

        osz_t = torch.tensor(shape_out, device=dev, dtype=torch.int64)
        isz_t = torch.tensor(strides_in, device=dev, dtype=torch.int64)

        out = torch.empty(shape_out, device=dev, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _expm1_rot90_kernel[grid](
            x, out,
            osz_t, isz_t, osz_t,
            total,
            D=D, d0=d0, d1=d1, kmod=kmod,
            S0=S0, S1=S1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
