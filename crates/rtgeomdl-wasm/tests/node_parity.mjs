import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { createRequire } from "node:module";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: { "pkg-dir": { type: "string" } } });
const root = resolve(values["pkg-dir"] ?? resolve(import.meta.dirname, "../../../target/wasm-pkg"));
const pkg = JSON.parse(readFileSync(resolve(root, "package.json")));
const ref = JSON.parse(readFileSync(new URL("reference_fixture.json", import.meta.url)));
assert.equal(pkg.name, "rtgeomdl-wasm");
assert.equal(pkg.license, "MIT");
assert.equal(pkg.exports["."].node, pkg.exports["./node"]);
assert.equal(pkg.exports["."].browser, pkg.exports["./web"]);
for (const file of ["LICENSE", "README.md", pkg.types]) assert.ok(statSync(resolve(root, file)).size);
for (const folder of ["web", "node"]) {
  assert.equal(pkg.exports["./" + folder], "./" + folder + "/rtgeomdl_wasm.js");
  for (const suffix of [".js", ".d.ts", "_bg.wasm", "_bg.wasm.d.ts"]) {
    assert.ok(statSync(resolve(root, folder, "rtgeomdl_wasm" + suffix)).size);
  }
}
const api = createRequire(import.meta.url)(root);
const { WasmNurbsCurve: Curve, WasmNurbsSurface: Surface } = api;
let maxDiff = 0;
const checked = new Set();
function exact(key, value) {
  assert.deepEqual(value, ref[key], key);
  checked.add(key);
}
function near(key, value) {
  const expected = [ref[key]].flat();
  const actual = typeof value === "number" ? [value] : value;
  assert.equal(actual.length, expected.length, key);
  expected.forEach((x, i) => {
    const diff = Math.abs(actual[i] - x);
    assert.ok(diff <= 1e-12, key + "[" + i + "] diff " + diff);
    maxDiff = Math.max(maxDiff, diff);
  });
  checked.add(key);
}

const f = (...xs) => new Float64Array(xs);
const u = 0.375, v = 0.625;
const us = f(0, u, 1), vs = f(1, v, 0);
const target = f(0.4, 0.6, 0.3);
const k = f(0, 0, 0, 1, 1, 1), linear = f(0, 0, 1, 1);
const span = api.findSpan(2, 2, u, k);
exact("span", span);
near("basis", api.basisFuns(span, u, 2, k));
near("ders", api.dersBasisFuns(span, u, 2, 2, k));
const knots = api.generateUniformKnots(2, 5);
near("knots", knots);
near("greville", api.grevilleAbscissae(2, knots));
near("pairs", api.uniqueKnotsAndMults(knots));
near("circle", api.makeNurbsCircle([0,0,0], [1,0,0], [0,1,0], 2, 0, Math.PI/2).eval(u));

const cp = f(0,0,0, 1,2,1, 2,0,1);
const weights = f(1,0.75,1);
const c = new Curve(2, 3, cp, k, weights);
assert.deepEqual([c.degree,c.dim,c.numCtrlpts,c.isRational,c.isClamped], [2,3,3,true,true]);
assert.deepEqual([c.ctrlpts(),c.knots(),c.weights(),c.domain()], [cp,k,weights,f(0,1)]);
near("curve", c.eval(u));
near("curveBatch", c.evalBatch(us));
near("curveDers", c.evalDers(u, 2));
near("tangent", c.tangent(u));
near("curvature", c.curvature(u));
near("arc", c.arcLength(u, v, 1e-9));
near("total", c.totalArcLength(1e-9));
near("resample", c.resampleArcLength(4, 1e-9));
near("bounds", c.hullAabb());
const p = c.projectPoint(target);
near("projection", [p.u,p.distance]);
near("point", p.point());
exact("iterations", p.iterations);
exact("converged", p.converged);
const batch = c.projectPointsBatch([...target,2,0,1]);
for (const key of ["params","points","distances"]) near(key, batch[key]());
for (const [key, array] of [["batchIterations",batch.iterations()],["batchConverged",batch.converged()]]) {
  assert.ok(array instanceof Uint32Array);
  exact(key, key === "batchIterations" ? [...array] : [...array].map(Boolean));
  assert.ok(array.every((x,i) => x === Number(ref[key][i])));
}
assert.equal(c.projectPoint(c.eval(u), u, 10, 1e-9, 1e-9).u, u);
assert.deepEqual(c.projectPointsBatch(c.eval(u), f(u)).params(), f(u));

const net = f(0,0,0, 0,1,0, 1,0,0, 1,1,1);
const sw = f(1,1,1,1.25);
const args = [1,1,2,2,3,net,linear,linear];
const s = new Surface(...args, sw);
assert.deepEqual([s.degreeU,s.degreeV,s.numCtrlptsU,s.numCtrlptsV,s.dim,s.isRational], [1,1,2,2,3,true]);
assert.deepEqual([s.ctrlpts(),s.knotsU(),s.knotsV(),s.weights(),s.domainU(),s.domainV()],
  [net,linear,linear,sw,f(0,1),f(0,1)]);
for (const omitted of [undefined,null]) {
  const planar = new Curve(2,2,[0,0,1,2,2,0],k,omitted);
  near("signed", planar.signedCurvature2d(u));
  assert.equal(planar.weights(), undefined);
  assert.equal(new Surface(...args, omitted).isRational, false);
}
near("surface", s.eval(u,v));
near("surfaceBatch", s.evalBatch(us,vs));
near("grid", s.evalGrid(us,vs));
near("surfaceDers", s.evalDers(u,v,2));
near("normal", s.normal(u,v));
near("normalBatch", s.normalBatch(us,vs));
const curv = s.curvature(u,v);
near("surfaceCurvature", [curv.gaussian,curv.mean,curv.principalMin,curv.principalMax]);
near("curvatureNormal", curv.normal());
exact("degenerate", curv.degenerate);
for (const [name, hit] of [["global",s.projectPoint(target)],["local",s.projectPointLocal(target,u,v)]]) {
  near(name, [hit.u,hit.v,hit.distance]);
  near(name+"Point", hit.point());
  exact(name+"Iterations", hit.iterations);
  exact(name+"Converged", hit.converged);
}
assert.ok(s.projectPoint(target,u,v,50,1e-9,1e-9).converged);
assert.ok(s.projectPointLocal(target,u,v,50,1e-9,1e-9).converged);
for (const [name, mesh] of [["uniform",s.tessellateUniform(3,3)],["adaptive",s.tessellateAdaptive(0.01,2)]]) {
  const vertices = mesh.vertices(), normals = mesh.normals(), uvs = mesh.uvs(), faces = mesh.faces();
  near(name+"Vertices", vertices);
  near(name+"Normals", normals);
  near(name+"Uvs", uvs);
  exact(name+"Faces", [...faces]);
  assert.equal(mesh.dim, 3);
  assert.ok(vertices.length && vertices.length % 3 === 0 && vertices.every(Number.isFinite));
  assert.equal(normals.length, vertices.length);
  for (let i=0; i<normals.length; i+=3) {
    assert.ok(Math.abs(Math.hypot(...normals.subarray(i,i+3))-1) <= 1e-12);
  }
  assert.equal(uvs.length, vertices.length / 3 * 2);
  assert.ok(uvs.every(x => x >= 0 && x <= 1));
  assert.ok(faces instanceof Uint32Array && faces.length && faces.length % 3 === 0);
  assert.ok(faces.every(i => i < vertices.length / 3));
}

let errors = 0;
function rejects(call) {
  assert.throws(call, e => e.constructor === Error && e.message.length > 0);
  near("curve", c.eval(u));
  near("surface", s.eval(u,v));
  errors++;
}
for (const [shape, params] of [[c,[us]],[s,[us,vs]]]) {
  const expected = shape.evalBatch(...params);
  const short = new Float64Array(expected.length-1).fill(42);
  rejects(() => shape.evalBatchInto(...params, short));
  assert.ok(short.every(x => x === 42));
  const out = new Float64Array(expected.length).fill(NaN);
  shape.evalBatchInto(...params, out);
  assert.deepEqual(out, expected);
}
rejects(() => new Curve(2,3,cp,linear));
rejects(() => new Curve(2,3,cp,k,[1,-1,1]));
rejects(() => new Surface(...args,[1,1,0,1]));
rejects(() => new Curve(2,3,cp.slice(1),k));
rejects(() => c.eval(-1));
rejects(() => s.eval(0,2));
rejects(() => s.projectPoint(target,u));
rejects(() => s.projectPoint(target,undefined,v));
rejects(() => s.projectPointLocal(target,u));
assert.deepEqual(checked, new Set(Object.keys(ref)));
console.log(checked.size, "fixture fields passed,", errors, "error cases passed, max absolute diff", maxDiff);
