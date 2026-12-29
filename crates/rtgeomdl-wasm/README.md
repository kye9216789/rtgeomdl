# rtgeomdl-wasm

CPU-only NURBS geometry for JavaScript and TypeScript. The isolated Rust crate uses
rtgeomdl-core without default features. No Python, GPU or browser APIs are required.
Each wrapper ships with TypeScript declarations and its adjacent WASM binary.

Serve the extracted directory over HTTP and initialize once in a browser module.

```js
import init, { WasmNurbsCurve, WasmNurbsSurface } from "./web/rtgeomdl_wasm.js";
await init();
```

In Node.js the CommonJS wrapper initializes synchronously.

```js
const { WasmNurbsCurve, WasmNurbsSurface } = require("./node/rtgeomdl_wasm.js");
```

Use either import with the following code. Control points are flat, with v varying
fastest on surfaces. Omit weights for polynomial splines.

```js
const f = (...xs) => new Float64Array(xs);
const k = f(0, 0, 1, 1);
const curve = new WasmNurbsCurve(1, 2, f(0, 0, 2, 1), k);
const us = f(0, 0.5, 1);
const out = new Float64Array(us.length * curve.dim);
curve.evalBatchInto(us, out);
console.log(curve.eval(0.5), out);

const surface = new WasmNurbsSurface(1, 1, 2, 2, 3,
  f(0,0,0, 0,1,0, 1,0,0, 1,1,1), k, k, f(1,1,1,1.25));
console.log(surface.eval(0.4, 0.6));
const mesh = surface.tessellateUniform(8, 8);
console.log(mesh.vertices(), mesh.faces());
const hit = surface.projectPointLocal(f(0.4, 0.6, 0.3), 0.4, 0.6);
console.log(hit.converged, hit.point());
hit.free();
mesh.free();
surface.free();
curve.free();
```

Local projection requires both seeds and can converge to a local minimum.
For global projection, pass both seeds or omit both. Check convergence before
using a result. Invalid inputs throw JavaScript errors.

Pass finite JavaScript numbers for scalar arguments and unsigned 32-bit integers
for counts, indices, degrees and orders. Omit optional numeric arguments or pass
`undefined`. An explicit `null` is invalid for these arguments.
If `evalBatchInto` throws, discard its output buffer because it may contain partial results.

`findSpan`, `basisFuns` and `dersBasisFuns` require a finite parameter in the closed
domain `[knots[degree], knots[knots.length - 1 - degree]]`. Supply a finite,
nondecreasing knot vector with a nonempty domain. The supplied span must have
positive width and contain the parameter, including either endpoint.
