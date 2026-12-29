from ._triton_kernels import _HAS_TRITON, tl, triton


def search_depth(n, degree):
    return (n - degree - 1).bit_length()


if _HAS_TRITON:

    @triton.jit
    def _basis(K, x, last, valid, P: tl.constexpr, DEPTH: tl.constexpr,
               ORDER: tl.constexpr, STRIDE: tl.constexpr):
        first = tl.full(x.shape, 0, tl.int32 if valid is None else tl.int64)
        for bit in tl.static_range(DEPTH - 1, -1, -1):
            test = first + (1 << bit)
            inside = test <= last - P
            knot = tl.load(K + (P + test) * STRIDE, inside, 0.)
            first = tl.where(inside & (knot <= x), test, first)
        zero = tl.full(x.shape, 0, x.dtype)
        rows = ()
        for order in tl.static_range(ORDER + 1):
            values = (zero + 1.,)
            for j in tl.static_range(1, P + 1):
                left = ()
                right = (zero,)
                for i in tl.static_range(j):
                    lo = tl.load(K + (first + P + 1 - j + i) * STRIDE)
                    hi = tl.load(K + (first + P + 1 + i) * STRIDE)
                    if valid is not None:
                        lo = tl.where(valid, lo, 0.)
                        hi = tl.where(valid, hi, 1.)
                    if j <= P - order:
                        left += (values[i] * ((hi - x) / (hi - lo)),)
                        right += (values[i] * ((x - lo) / (hi - lo)),)
                    else:
                        flux = values[i] / (hi - lo)
                        left += (-flux,)
                        right += (flux,)
                left += (zero,)
                values = ()
                for i in tl.static_range(j + 1):
                    value = left[i] + right[i]
                    if order > P:
                        value = zero
                    elif j > P - order:
                        value = value * j
                    values += (value,)
            rows += (values,)
        return first, rows
