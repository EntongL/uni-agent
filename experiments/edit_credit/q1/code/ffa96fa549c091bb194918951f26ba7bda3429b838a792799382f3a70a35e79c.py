import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x shape: (N, 3, H, W)
    # argsort along dim=1 (size 3)
    # Each program handles one (n, h, w) position
    # out is flattened result: shape (N*3*H*W)
    # For each (n, h, w), we need to argsort the 3 values x[n, :, h, w]
    # and store the indices in out at the flattened position

    pid = tl.program_id(0)
    # total elements in H*W grid
    hw = H * W
    # pid maps to (n, h*w) position
    n = pid // hw
    hw_idx = pid % hw
    h = hw_idx // W
    w = hw_idx % W

    # Load the 3 values along dim=1
    # x[n, 0, h, w], x[n, 1, h, w], x[n, 2, h, w]
    base = n * 3 * H * W + h * W + w
    # stride for dim=1 is H*W
    stride = H * W
    v0 = tl.load(x_ptr + base + 0 * stride)
    v1 = tl.load(x_ptr + base + 1 * stride)
    v2 = tl.load(x_ptr + base + 2 * stride)

    # Argsort: find permutation that sorts [v0, v1, v2]
    # Result is indices [i0, i1, i2] such that v[i0] <= v[i1] <= v[i2]
    # We need to compute the argsort indices

    # Compare and determine sorted order
    # Start with identity permutation [0, 1, 2]
    # Sort by value

    # Determine the ranking of each element
    # rank of v0: number of elements strictly less than v0 + tie-breaking
    # For stable argsort (like torch), ties are broken by original index

    # torch.argsort uses stable sort, so for equal values, lower index comes first
    # rank_i = sum over j of (v_j < v_i) or (v_j == v_i and j < i)

    r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
    r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0)
    r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0)

    # Now we need to map ranks to positions
    # The element with rank 0 goes to position 0, rank 1 to position 1, rank 2 to position 2
    # out[base + 0*stride] = index of element with rank 0
    # out[base + 1*stride] = index of element with rank 1
    # out[base + 2*stride] = index of element with rank 2

    # For each output position p, find which input index has rank p
    # out_idx[p] = i where r_i == p

    # position 0 gets the element with rank 0
    out0 = tl.where(r0 == 0, 0, tl.where(r1 == 0, 1, 2))
    out1 = tl.where(r0 == 1, 0, tl.where(r1 == 1, 1, 2))
    out2 = tl.where(r0 == 2, 0, tl.where(r1 == 2, 1, 2))

    # Store to output (flattered layout)
    # Output shape is (N, 3, H, W) flattened to (N*3*H*W)
    # out[n, 0, h, w] = out0, out[n, 1, h, w] = out1, out[n, 2, h, w] = out2
    tl.store(out_ptr + base + 0 * stride, out0)
    tl.store(out_ptr + base + 1 * stride, out1)
    tl.store(out_ptr + base + 2 * stride, out2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H, W), dtype=torch.int32, device=x.device)
        total = N * H * W
        _argsort_dim1_kernel[(total,)](x, out, N, H, W, BLOCK=1)
        return out.flatten()
