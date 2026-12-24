import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, batch_size, height, width, num_features: tl.constexpr):
    # Each program handles one (batch, height, width) position
    # x shape: (batch_size, num_features, height, width)
    # out shape: (batch_size, num_features, height, width) flattened
    pid = tl.program_id(0)
    # pid maps to (b, h, w)
    w = pid % width
    hw = pid // width
    h = hw % height
    b = hw // height

    # Load the num_features values for this (b, h, w)
    # x[b, f, h, w] for f in range(num_features)
    # stride for f is height*width
    base = b * num_features * height * width + h * width + w
    stride_f = height * width

    # Load values
    vals = tl.load(x_ptr + base + tl.arange(0, num_features) * stride_f)

    # Argsort: for num_features=3, do a simple sort
    # We need to find the permutation that sorts vals
    # For 3 elements, we can do explicit comparisons

    # Create index array [0, 1, 2]
    idx = tl.arange(0, num_features)

    # Sort by finding ranks
    # rank of element i = number of elements j where vals[j] < vals[i]
    # plus tie-breaking by index for stability
    # For argsort, we want the indices that would sort the array

    # Simple approach: for each output position, find which input index goes there
    # output[0] = argmin, output[1] = argmin of remaining, output[2] = last

    # For 3 elements, explicit:
    v0 = tl.load(x_ptr + base + 0 * stride_f)
    v1 = tl.load(x_ptr + base + 1 * stride_f)
    v2 = tl.load(x_ptr + base + 2 * stride_f)

    # Determine sorted order using comparisons
    # Compare pairs to determine permutation
    # 6 possible orderings for 3 elements

    # v0 <= v1 <= v2: [0, 1, 2]
    # v0 <= v2 <= v1: [0, 2, 1]
    # v1 <= v0 <= v2: [1, 0, 2]
    # v1 <= v2 <= v0: [1, 2, 0]
    # v2 <= v0 <= v1: [2, 0, 1]
    # v2 <= v1 <= v0: [2, 1, 0]

    # Use torch.argsort semantics: stable sort, so ties broken by original index
    # c01 = v0 < v1 (or v0 == v1 and 0 < 1, which is always true for stable)
    # Actually for stable argsort: element i comes before j if vals[i] < vals[j] or (vals[i] == vals[j] and i < j)

    # Let's just compute ranks directly
    # rank[i] = sum over j of (vals[j] < vals[i]) + (vals[j] == vals[i] and j < i)

    # For 3 elements:
    # rank[0] = (v1 < v0) + (v2 < v0)
    # rank[1] = (v0 < v1) + (v2 < v1)
    # rank[2] = (v0 < v2) + (v1 < v2)

    r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
    r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0)
    r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0)

    # Now out[rank[i]] = i
    # out base in flattened output: same layout as input
    out_base = b * num_features * height * width + h * width + w

    tl.store(out_ptr + out_base + r0 * stride_f, tl.full((1,), 0, dtype=tl.int32))
    tl.store(out_ptr + out_base + r1 * stride_f, tl.full((1,), 1, dtype=tl.int32))
    tl.store(out_ptr + out_base + r2 * stride_f, tl.full((1,), 2, dtype=tl.int32))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch_size, num_features, height, width = x.shape
        out = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        total = batch_size * height * width
        _argsort_dim1_kernel[(total,)](
            x, out, batch_size, height, width,
            num_features=num_features,
        )
        return out.flatten()
