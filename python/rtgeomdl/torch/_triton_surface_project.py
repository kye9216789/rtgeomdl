"""CUDA surface projection. The Torch implementation owns validation and fallback."""

import torch

from ._triton_kernels import _HAS_TRITON, _is_triton_available, tl, triton


def supported(device, pu, pv, dim):
    return (device.type == "cuda" and 1 <= pu <= 3 and 1 <= pv <= 3
            and dim in (2, 3) and not torch.are_deterministic_algorithms_enabled()
            and _is_triton_available() and hasattr(tl, "gather"))


if _HAS_TRITON:

    @triton.jit
    def _seeds(X, Grid, U, V, SeedsU, SeedsV, M, MU: tl.constexpr, MV: tl.constexpr,
               D: tl.constexpr, SHARED: tl.constexpr, N: tl.constexpr):
        # One program per target. Keep the eight-neighbour minimum test and
        # the eager solver's rank-matched non-minimum fillers.
        t = tl.program_id(0)
        b = 0 if SHARED else t // M
        i = tl.arange(0, N)
        dist = tl.full((N,), 0, X.dtype.element_ty)
        for c in tl.static_range(D):
            delta = tl.load(Grid + (b * MU * MV + i) * D + c, i < MU * MV, 0.) - tl.load(X + t * D + c)
            dist += delta * delta
        dist = tl.where(i < MU * MV, dist, float("inf"))
        local = i < MU * MV
        for du in tl.static_range(-1, 2):
            for dv in tl.static_range(-1, 2):
                if du != 0 or dv != 0:
                    row = i // MV + du
                    col = i % MV + dv
                    outside = (row < 0) | (row >= MU) | (col < 0) | (col >= MV)
                    other = tl.gather(dist, (i + N + du * MV + dv) % N, axis=0)
                    local = local & (outside | (dist <= other))
        minima = tl.where(local, dist, float("inf"))
        rest = tl.where(local, float("inf"), dist)
        for k in tl.static_range(4):
            a = tl.argmin(minima, axis=0)
            z = tl.argmin(rest, axis=0)
            idx = tl.where(tl.min(minima, axis=0) < float("inf"), a, z)
            tl.store(SeedsU + 4 * t + k, tl.load(U + idx // MV))
            tl.store(SeedsV + 4 * t + k, tl.load(V + idx % MV))
            minima = tl.where(i == a, float("inf"), minima)
            rest = tl.where(i == z, float("inf"), rest)

    @triton.jit
    def _basis(K, x, P: tl.constexpr, STOP: tl.constexpr, ORDER: tl.constexpr):
        # Upper bound in K[P+1:STOP], excluding the repeated right endpoint.
        first = tl.full(x.shape, 0, tl.int32)
        # The 2048-sample grid cap and C1 interior multiplicities bound
        # the number of knots searched on either axis below 2048.
        for bit in tl.static_range(10, -1, -1):
            if (1 << bit) <= STOP - P - 1:
                test = first + (1 << bit)
                knot = tl.load(K + P + test, test < STOP - P, 0.)
                first = tl.where((test < STOP - P) & (knot <= x), test, first)
        zero = tl.full(x.shape, 0, x.dtype)
        rows = ()
        for order in tl.static_range(ORDER + 1):
            values = (zero + 1.,)
            for j in tl.static_range(1, P + 1):
                left = ()
                right = (zero,)
                for i in tl.static_range(j):
                    lo = tl.load(K + first + P + 1 - j + i)
                    hi = tl.load(K + first + P + 1 + i)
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

    @triton.jit
    def _row(values, i, P: tl.constexpr):
        value = values[0]
        for j in tl.static_range(1, P + 1):
            value = tl.where(i == j, values[j], value)
        return value

    @triton.jit
    def _patch(Pts, W, Ku, Kv, base, u, v, NV: tl.constexpr, PU: tl.constexpr,
               PV: tl.constexpr, EU: tl.constexpr, EV: tl.constexpr,
               D: tl.constexpr, RAT: tl.constexpr, ORDER: tl.constexpr):
        i0, a = _basis(Ku, u, PU, EU, ORDER)
        j0, b = _basis(Kv, v, PV, EV, ORDER)
        origin = base + i0 * NV + j0
        zero = tl.full(u.shape, 0, u.dtype)
        scale = zero + 1.
        if RAT:
            scale = zero
            for i in tl.static_range(PU + 1):
                for j in tl.static_range(PV + 1):
                    scale = tl.maximum(scale, tl.load(W + origin + i * NV + j))
        # Homogeneous denominator first. Center the controls before summing.
        channels = ()
        for c in tl.static_range(-1, D):
            s = zero
            su = zero
            sv = zero
            suu = zero
            suv = zero
            svv = zero
            if c >= 0 or RAT:
                # Limit the live control net to one row, especially for FP64 cubics.
                for i in tl.range(PU + 1, loop_unroll_factor=1):
                    r = zero
                    rv = zero
                    rvv = zero
                    for j in tl.static_range(PV + 1):
                        idx = origin + i * NV + j
                        h = zero + 1.
                        if c >= 0:
                            h = tl.load(Pts + idx * D + c) - tl.load(Pts + origin * D + c)
                        if RAT:
                            h = h * (tl.load(W + idx) / scale)
                        r += b[0][j] * h
                        if ORDER >= 1:
                            rv += b[1][j] * h
                        if ORDER == 2:
                            rvv += b[2][j] * h
                    s += _row(a[0], i, PU) * r
                    if ORDER >= 1:
                        su += _row(a[1], i, PU) * r
                        sv += _row(a[0], i, PU) * rv
                    if ORDER == 2:
                        suu += _row(a[2], i, PU) * r
                        suv += _row(a[1], i, PU) * rv
                        svv += _row(a[0], i, PU) * rvv
            if c == -1:
                den = s if RAT else zero + 1.
                ru = su / den
                rv_w = sv / den
                ruu = suu / den
                ruv = suv / den
                rvv_w = svv / den
            else:
                if RAT:
                    s = s / den
                    su = su / den - ru * s
                    sv = sv / den - rv_w * s
                    suu = suu / den - 2. * ru * su - ruu * s
                    suv = suv / den - ru * sv - rv_w * su - ruv * s
                    svv = svv / den - 2. * rv_w * sv - rvv_w * s
                channels += ((s + tl.load(Pts + origin * D + c), su, sv, suu, suv, svv, s),)
        return channels, origin, a, b, den * scale, ru, rv_w

    @triton.jit
    def _metrics(p, x, u, v, ulo, uhi, vlo, vhi, tu, tv, ptol, ctol,
                 D: tl.constexpr, EPS: tl.constexpr):
        z = tl.full(u.shape, 0, u.dtype)
        d2 = z
        uu = z
        vv = z
        for c in tl.static_range(D):
            r = p[c][0] - x[c]
            d2 += r * r
            uu += p[c][1] * p[c][1]
            vv += p[c][2] * p[c][2]
        d = tl.sqrt(d2)
        un = tl.sqrt(uu)
        vn = tl.sqrt(vv)
        ud = un * (uhi - ulo) <= tu
        vd = vn * (vhi - vlo) <= tv
        cu = z
        cv = z
        g = z
        ku = z
        kv = z
        kuv = z
        for c in tl.static_range(D):
            nr = (p[c][0] - x[c]) / tl.maximum(d, EPS)
            nu = tl.where(ud, 0., p[c][1] / tl.maximum(un, EPS))
            nv = tl.where(vd, 0., p[c][2] / tl.maximum(vn, EPS))
            cu += nr * nu
            cv += nr * nv
            g += nu * nv
            ku += nr * p[c][3]
            kuv += nr * p[c][4]
            kv += nr * p[c][5]
        ku = tl.where(ud | (d == 0), 0., ku * (d / uu))
        kv = tl.where(vd | (d == 0), 0., kv * (d / vv))
        kuv = tl.where(ud | vd | (d == 0), 0., kuv * (d / (un * vn)))
        lock_u = ud | ((u <= ulo) & (cu > 0.)) | ((u >= uhi) & (cu < 0.))
        lock_v = vd | ((v <= vlo) & (cv > 0.)) | ((v >= vhi) & (cv < 0.))
        gu = tl.where(lock_u, 0., cu)
        gv = tl.where(lock_v, 0., cv)
        kkt = (d <= ptol) | ((tl.abs(gu) <= ctol) & (tl.abs(gv) <= ctol))
        return d, un, vn, cu, cv, g, ku, kuv, kv, lock_u, lock_v, kkt, gu * gu + gv * gv

    @triton.jit
    def _solve(a, b, c, f, g, tol):
        det = a * c - b * b
        scale = tl.maximum(1., tl.maximum(a * a + b * b, b * b + c * c))
        ok = (a > 0.) & (c > 0.) & (det > tol * scale) & (det < float("inf"))
        x = (c * f - b * g) / det
        y = (a * g - b * f) / det
        return ok & (tl.abs(x) < float("inf")) & (tl.abs(y) < float("inf")), x, y

    @triton.jit
    def _direction(m, wu, wv, REG: tl.constexpr, EPS: tl.constexpr):
        d, un, vn, cu, cv, g, ku, kuv, kv, lu, lv, kkt, merit = m
        a = 1. + ku
        b = g + kuv
        c = 1. + kv
        x = -cu
        y = -cv
        # Try in reverse priority, retaining the best valid descent step.
        for i in tl.static_range(3):
            if i == 2:
                ok, dx, dy = _solve(a, b, c, -cu, -cv, REG)
            else:
                diag = tl.full(d.shape, 1.000001 if i == 0 else 1., d.dtype)
                ok, dx, dy = _solve(diag, g, diag, -cu, -cv, 1.e-12 if i == 1 and REG < 1.e-10 else REG)
            use = ok & (cu * dx + cv * dy < 0.)
            x = tl.where(use, dx, x)
            y = tl.where(use, dy, y)
        x = tl.where(lu, 0., tl.where(lv, -cu / tl.where(a > REG, a, 1.), x))
        y = tl.where(lv, 0., tl.where(lu, -cv / tl.where(c > REG, c, 1.), y))
        du = x * (d / tl.maximum(un, EPS))
        dv = y * (d / tl.maximum(vn, EPS))
        du = tl.where(tl.abs(du) < float("inf"), du, 0.)
        dv = tl.where(tl.abs(dv) < float("inf"), dv, 0.)
        cap = tl.maximum(1., tl.maximum(tl.abs(du) / (0.5 * wu), tl.abs(dv) / (0.5 * wv)))
        return du / cap, dv / cap

    @triton.jit
    def _refine(X, Pts, W, Ku, Kv, U, V, Scale, ScaleU, ScaleV, OutU, OutV, Point, Dist, Valid,
                Total, M, Limit, NU: tl.constexpr, NV: tl.constexpr, PU: tl.constexpr,
                PV: tl.constexpr, EU: tl.constexpr, EV: tl.constexpr, D: tl.constexpr,
                RAT: tl.constexpr, SHARED: tl.constexpr, PT: tl.constexpr, CT: tl.constexpr,
                BLOCK: tl.constexpr):
        lane = tl.arange(0, BLOCK)
        idx = tl.program_id(0) * BLOCK + lane
        live = idx < 4 * Total
        t = tl.where(live, idx // 4, 0)
        batch = t * 0 if SHARED else t // M
        base = batch * (NU * NV)
        ulo = tl.load(Ku + PU)
        uhi = tl.load(Ku + NU)
        vlo = tl.load(Kv + PV)
        vhi = tl.load(Kv + NV)
        wu = uhi - ulo
        wv = vhi - vlo
        u = tl.load(U + idx, live, 0.)
        v = tl.load(V + idx, live, 0.)
        u = tl.minimum(uhi, tl.maximum(ulo, u))
        v = tl.minimum(vhi, tl.maximum(vlo, v))
        x = ()
        norm = tl.full((BLOCK,), 0, u.dtype)
        for c in tl.static_range(D):
            xc = tl.load(X + t * D + c)
            x += (xc,)
            norm += xc * xc
        geom = tl.load(Scale + batch)
        target = tl.maximum(geom, tl.sqrt(norm))
        # CUDA uses the same promoted double workspace as Torch, including
        # for float input. Keep tolerances in that workspace's precision.
        tu = 1.e-13 * tl.maximum(tl.load(ScaleU + batch), 1.e-300)
        tv = 1.e-13 * tl.maximum(tl.load(ScaleV + batch), 1.e-300)
        ptol = tl.maximum(1.e-12 * geom, 1.e-300) if PT is None else tl.full((BLOCK,), PT, u.dtype)
        ctol = tl.full((BLOCK,), CT, u.dtype)
        flat: tl.constexpr = 1.4210854715202004e-14
        # Each trip evaluates one trial. Accepted trials already have the
        # derivatives for the next Newton step. Rejected lanes keep their
        # previous point and halve the step independently of their peers.
        active = live
        valid = ~live
        zero = tl.full((BLOCK,), 0, u.dtype)
        d = zero
        merit = zero
        un = zero
        vn = zero
        du = zero
        dv = zero
        px = zero
        py = zero
        pz = zero
        count = tl.full((BLOCK,), -1, tl.int32)
        trial = tl.full((BLOCK,), 0, tl.int32)
        while tl.sum(active.to(tl.int32), 0) > 0:
            nu = tl.minimum(uhi, tl.maximum(ulo, u + du))
            nv = tl.minimum(vhi, tl.maximum(vlo, v + dv))
            patch = _patch(Pts, W, Ku, Kv, base, nu, nv, NV, PU, PV, EU, EV, D, RAT, 2)
            m = _metrics(patch[0], x, nu, nv, ulo, uhi, vlo, vhi, tu, tv, ptol, ctol, D, 1.e-300)
            tol = flat * tl.maximum(d, target)
            initial = count < 0
            tie = (trial == 0) & (m[0] <= d + tol) & (m[11] | (m[12] < merit))
            take = active & (initial | (m[0] < d) | tie)
            su = tl.abs(nu - u)
            sv = tl.abs(nv - v)
            du_rel = su / wu
            dv_rel = sv / wv
            small = (su * un + sv * vn <= ptol) & (du_rel * du_rel + dv_rel * dv_rel <= 1.e-24)
            exhausted = active & (~take) & (trial == 15)
            stalled = exhausted & (d <= flat * target + tol)
            valid = valid | stalled | (take & (m[11] | ((~initial) & small)))
            count = count + take.to(tl.int32)
            active = active & (~valid) & (~exhausted) & (count < Limit)
            trial = tl.where(take, 0, trial + 1)
            u = tl.where(take, nu, u)
            v = tl.where(take, nv, v)
            d = tl.where(take, m[0], d)
            un = tl.where(take, m[1], un)
            vn = tl.where(take, m[2], vn)
            merit = tl.where(take, m[12], merit)
            px = tl.where(take, patch[0][0][0], px)
            py = tl.where(take, patch[0][1][0], py)
            if D == 3:
                pz = tl.where(take, patch[0][2][0], pz)
            step_u, step_v = _direction(m, wu, wv, 1.e-14, 1.e-300)
            du = tl.where(take, step_u, du * 0.5)
            dv = tl.where(take, step_v, dv * 0.5)
        valid = valid & (d < float("inf"))
        scores = tl.reshape(tl.where(valid, d, float("inf")), (BLOCK // 4, 4))
        winner = tl.argmin(scores, axis=1)
        selected = tl.reshape(winner[:, None] == tl.arange(0, 4)[None, :], (BLOCK,))
        mask = live & selected
        tl.store(OutU + t, u, mask)
        tl.store(OutV + t, v, mask)
        tl.store(Dist + t, d, mask)
        tl.store(Valid + t, valid, mask)
        tl.store(Point + t * D, px, mask)
        tl.store(Point + t * D + 1, py, mask)
        if D == 3:
            tl.store(Point + t * D + 2, pz, mask)


def _metadata(ua, va, dim, rational, shared):
    return dict(NU=ua.n_ctrl, NV=va.n_ctrl, PU=ua.degree, PV=va.degree,
                EU=ua.f64_plan._stop, EV=va.f64_plan._stop, D=dim, RAT=rational, SHARED=shared)


def project(x, p, w, ua, va, grid, points, scales, shared, point_tol, cosine_tol, max_iter):
    total = x.shape[0] * x.shape[1]
    m, dim = x.shape[-2:]
    mu, mv = grid.u_grid.numel(), grid.v_grid.numel()
    x = x.contiguous()
    p = p.contiguous()
    w = w.contiguous() if w is not None else None
    seeds = x.new_empty((2, total * 4))
    out = x.new_empty((3, total))
    point = x.new_empty((total, dim))
    valid = torch.empty(total, device=x.device, dtype=torch.bool)
    with torch.cuda.device(x.device):
        _seeds[(total,)](x, points.contiguous(), grid.u_grid, grid.v_grid, seeds[0], seeds[1],
                         m, mu, mv, dim, shared, triton.next_power_of_2(mu * mv))
        _refine[(triton.cdiv(total * 4, 32),)](
            x, p, w, ua.f64_plan._knots, va.f64_plan._knots, seeds[0], seeds[1],
            *scales, out[0], out[1], point, out[2], valid, total, m, max_iter,
            **_metadata(ua, va, dim, w is not None, shared),
            PT=point_tol, CT=float(cosine_tol), BLOCK=32, num_warps=1, num_stages=1,
        )
    return out[0], out[1], out[2], valid, point


if _HAS_TRITON:

    @triton.jit
    def _adjoint(p, r, gy, gu, gv, u, v, d, ulo, uhi, vlo, vhi, D: tl.constexpr):
        # Pull the point seed through the tangent, then solve on free axes.
        z = tl.full(d.shape, 0, d.dtype)
        uu = z
        uv = z
        vv = z
        ru = z
        rv = z
        ruu = z
        ruv = z
        rvv = z
        au = z
        av = z
        for c in tl.static_range(D):
            s, su, sv, suu, suv, svv, centered = p[c]
            gu += gy[c] * su
            gv += gy[c] * sv
            uu += su * su
            uv += su * sv
            vv += sv * sv
            ru += r[c] * su
            rv += r[c] * sv
            ruu += r[c] * suu
            ruv += r[c] * suv
            rvv += r[c] * svv
            au += suu * suu
            av += svv * svv
        eu = 3.552713678800501e-15 * tl.maximum(1., tl.maximum(uhi - ulo, tl.maximum(tl.abs(ulo), tl.abs(uhi))))
        ev = 3.552713678800501e-15 * tl.maximum(1., tl.maximum(vhi - vlo, tl.maximum(tl.abs(vlo), tl.abs(vhi))))
        cu = ru / (tl.sqrt(uu) * d)
        cv = rv / (tl.sqrt(vv) * d)
        lock_u = ((u <= ulo + eu) & (cu > 1.e-10)) | ((u >= uhi - eu) & (cu < -1.e-10))
        lock_v = ((v <= vlo + ev) & (cv > 1.e-10)) | ((v >= vhi - ev) & (cv < -1.e-10))
        au = d * tl.sqrt(au)
        av = d * tl.sqrt(av)
        du = tl.maximum(tl.sqrt(uu), tl.sqrt(au))
        dv = tl.maximum(tl.sqrt(vv), tl.sqrt(av))
        a = (uu + ruu) / (du * du)
        b = (uv + ruv) / (du * dv)
        h = (vv + rvv) / (dv * dv)
        ok_u = (du > 0.) & (a > 1.e-12 * ((uu + au) / (du * du))) & (a < float("inf"))
        ok_v = (dv > 0.) & (h > 1.e-12 * ((vv + av) / (dv * dv))) & (h < float("inf"))
        ok, x, y = _solve(a, b, h, -gu / du, -gv / dv, 1.e-12)
        bad = ((~lock_u) & (~ok_u)) | ((~lock_v) & (~ok_v)) | ((~lock_u) & (~lock_v) & (~ok))
        lu = tl.where(lock_u | bad, 0., tl.where(lock_v, -gu / (uu + ruu), x / du))
        lv = tl.where(lock_v | bad, 0., tl.where(lock_u, -gv / (vv + rvv), y / dv))
        return lu, lv, bad

    @triton.jit
    def _pull(X, Pts, W, Ku, Kv, U, V, Dist, Gu, Gv, Gy, Gd, Gx, Gp, Gw, Bad, Total, M,
              NU: tl.constexpr, NV: tl.constexpr, PU: tl.constexpr, PV: tl.constexpr,
              EU: tl.constexpr, EV: tl.constexpr, D: tl.constexpr, RAT: tl.constexpr,
              SHARED: tl.constexpr, IFT: tl.constexpr, SQ: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = idx < Total
        t = tl.where(live, idx, 0)
        base = t * 0 if SHARED else (t // M) * (NU * NV)
        u = tl.load(U + t)
        v = tl.load(V + t)
        d = tl.load(Dist + t)
        z = tl.full((BLOCK,), 0, u.dtype)
        p, origin, a, b, den, ru, rv = _patch(
            Pts, W, Ku, Kv, base, u, v, NV, PU, PV, EU, EV, D, RAT, 2 if IFT else 0,
        )
        r = ()
        gy = ()
        for c in tl.static_range(D):
            r += (p[c][0] - tl.load(X + t * D + c),)
            gy += (tl.load(Gy + t * D + c) if Gy is not None else z,)
        lu = z
        lv = z
        bad = ~live
        if IFT:
            gu = tl.load(Gu + t) if Gu is not None else z
            gv = tl.load(Gv + t) if Gv is not None else z
            lu, lv, bad = _adjoint(p, r, gy, gu, gv, u, v, d, tl.load(Ku + PU),
                                   tl.load(Ku + NU), tl.load(Kv + PV), tl.load(Kv + NV), D)
        tl.store(Bad + t, bad, live)
        gd = tl.load(Gd + t) if Gd is not None else z
        gs = ()
        correction = z
        for c in tl.static_range(D):
            direction = 2. * r[c] if SQ else tl.where(d > 0., r[c] / d, 0.)
            env = gd * direction
            tangent = lu * p[c][1] + lv * p[c][2]
            gs += (env + gy[c] + tangent,)
            tl.store(Gx + t * D + c, -env - tangent, live)
            correction += r[c] * tangent
        if Gp is not None or Gw is not None:
            for i in tl.range(PU + 1, loop_unroll_factor=1):
                for j in tl.static_range(PV + 1):
                    k = origin + i * NV + j
                    weight = tl.load(W + k) if RAT else z + 1.
                    ratio = weight / den
                    coeff = _row(a[0], i, PU) * b[0][j] * ratio
                    tangent_coeff = z
                    if IFT:
                        du = _row(a[1], i, PU) * b[0][j] * ratio - ru * coeff
                        dv = _row(a[0], i, PU) * b[1][j] * ratio - rv * coeff
                        tangent_coeff = du * lu + dv * lv
                    dw = -coeff * correction
                    for c in tl.static_range(D):
                        dp = coeff * gs[c] + tangent_coeff * r[c]
                        if Gp is not None:
                            tl.atomic_add(Gp + k * D + c, dp, live, sem="relaxed")
                        if Gw is not None:
                            delta = tl.load(Pts + k * D + c) - tl.load(Pts + origin * D + c)
                            dw += dp * (delta - p[c][6])
                    if Gw is not None:
                        tl.atomic_add(Gw + k, dw / weight, live, sem="relaxed")


def pull(x, p, w, ua, va, u, v, dist, m, shared, squared, ift, gu, gv, gy, gd, need_p, need_w):
    total, dim = x.shape
    gx = x.new_empty(x.shape)
    gp = p.new_zeros(p.shape) if need_p else None
    gw = w.new_zeros(w.shape) if need_w and w is not None else None
    bad = torch.empty_like(dist, dtype=torch.bool)
    seeds = tuple(None if g is None else g.to(x.dtype).contiguous() for g in (gu, gv, gy, gd))
    with torch.cuda.device(x.device):
        _pull[(triton.cdiv(total, 32),)](
            x.contiguous(), p.contiguous(), None if w is None else w.contiguous(),
            ua.f64_plan._knots, va.f64_plan._knots, u, v, dist, *seeds, gx, gp, gw, bad, total, m,
            **_metadata(ua, va, dim, w is not None, shared), IFT=ift, SQ=squared, BLOCK=32, num_warps=1, num_stages=1,
        )
    return gx, gp, gw, bad
