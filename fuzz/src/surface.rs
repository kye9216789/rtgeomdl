use rtgeomdl_core::{NurbsSurface, TriangleMesh};

use crate::{byte, close, coord, parameter, weight};

const NU: usize = 4;
const NV: usize = 5;

pub fn check(data: &[u8]) {
    let u = parameter(data, 0);
    let v = 1.0 - parameter(data, 1);
    let rational = byte(data, 2) & 1 != 0;
    let pts = [
        [0.0, 0.0, coord(data, 3)],
        [0.0, 1.0, coord(data, 4)],
        [1.0, 0.0, coord(data, 5)],
        [1.0, 1.0, coord(data, 6)],
    ];
    let weights =
        std::array::from_fn::<_, 4, _>(|i| if rational { weight(data, 7 + i) } else { 1.0 });
    let oracle = |s: f64, t: f64| {
        let b = [(1.0 - s) * (1.0 - t), (1.0 - s) * t, s * (1.0 - t), s * t];
        let bw: [f64; 4] = std::array::from_fn(|i| b[i] * weights[i]);
        let den = bw.iter().sum::<f64>();
        std::array::from_fn::<_, 3, _>(|d| (0..4).map(|i| bw[i] * pts[i][d]).sum::<f64>() / den)
    };
    let kv = vec![0.0, 0.0, 1.0, 1.0];
    let surf = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        pts.into_iter().flatten().collect(),
        kv.clone(),
        kv,
        rational.then(|| weights.to_vec()),
    )
    .unwrap();
    let (bottom, top) = surf.split_v(v).unwrap();
    assert_eq!(bottom.domain_v(), (0.0, v));
    assert_eq!(top.domain_v(), (v, 1.0));
    let edited = surf
        .insert_knot_u(u, 1)
        .unwrap()
        .elevate_degree_v(1)
        .unwrap();
    assert_eq!(edited.degree_v(), 2);
    assert_eq!(edited.knots_u(), &[0.0, 0.0, u, 1.0, 1.0]);
    for s in [0.0, u, 1.0] {
        for t in [0.0, 0.5 * v, v, 0.5 * (1.0 + v), 1.0] {
            let expected = oracle(s, t);
            close(&edited.eval(s, t).unwrap(), &expected, 2e-12);
            if t <= v {
                close(&bottom.eval(s, t).unwrap(), &expected, 2e-12);
            }
            if t >= v {
                close(&top.eval(s, t).unwrap(), &expected, 2e-12);
            }
        }
    }
    let mesh = surf.tessellate_uniform(NU, NV).unwrap();
    check_mesh(&mesh);
    assert_eq!(mesh.vertices.len(), NU * NV * 3);
    for (index, xyz) in mesh.vertices.chunks_exact(3).enumerate() {
        let [u, v] = lattice_uv(index);
        close(xyz, &oracle(u, v), 2e-12);
    }
}

fn lattice_uv(index: usize) -> [f64; 2] {
    [
        (index / NV) as f64 / (NU - 1) as f64,
        (index % NV) as f64 / (NV - 1) as f64,
    ]
}

fn check_mesh(mesh: &TriangleMesh) {
    assert_eq!(mesh.dim, 3);
    assert_eq!(mesh.uvs.len(), NU * NV * 2);
    assert_eq!(mesh.faces.len(), (NU - 1) * (NV - 1) * 2 * 3);
    for (index, uv) in mesh.uvs.chunks_exact(2).enumerate() {
        let [u, v] = lattice_uv(index);
        let tol = 2.0 * f64::EPSILON;
        assert!(
            (uv[0] - u).abs() <= tol && (uv[1] - v).abs() <= tol,
            "UV lattice vertex {index}: expected ({u}, {v}), got {uv:?}"
        );
    }
    let mut cell_triangles = [[[0u8; 2]; NV - 1]; NU - 1];
    for triangle in mesh.faces.chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        assert!([a, b, c].iter().all(|&i| i < NU * NV));
        let uv = |i| (mesh.uvs[2 * i], mesh.uvs[2 * i + 1]);
        let (au, av) = uv(a);
        let (bu, bv) = uv(b);
        let (cu, cv) = uv(c);
        assert!((bu - au) * (cv - av) - (bv - av) * (cu - au) > 0.0);

        let rows = [a / NV, b / NV, c / NV];
        let cols = [a % NV, b % NV, c % NV];
        let row = *rows.iter().min().unwrap();
        let col = *cols.iter().min().unwrap();
        assert_eq!(
            *rows.iter().max().unwrap(),
            row + 1,
            "face must span one cell"
        );
        assert_eq!(
            *cols.iter().max().unwrap(),
            col + 1,
            "face must span one cell"
        );
        let mut mask = 0;
        for (r, c) in rows.into_iter().zip(cols) {
            mask |= 1 << (2 * (r - row) + c - col);
        }
        let slot = cell_triangles[row][col]
            .iter_mut()
            .find(|mask| **mask == 0)
            .expect("cell contains more than two triangles");
        *slot = mask;
    }
    for row in cell_triangles {
        for [first, second] in row {
            // Two triangles tile a cell only when they share one of its diagonals.
            assert!(
                matches!(first & second, 0b1001 | 0b0110),
                "cell must contain two complementary triangles"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regular_mesh() -> TriangleMesh {
        let mut faces = Vec::new();
        for i in 0..NU - 1 {
            for j in 0..NV - 1 {
                let a = (i * NV + j) as u32;
                let b = a + NV as u32;
                // The other valid diagonal from the production tessellator.
                faces.extend([a, b, a + 1, b, b + 1, a + 1]);
            }
        }
        TriangleMesh {
            vertices: Vec::new(),
            normals: Vec::new(),
            uvs: (0..NU * NV).flat_map(lattice_uv).collect(),
            faces,
            dim: 3,
        }
    }

    #[test]
    fn accepts_the_other_diagonal() {
        check_mesh(&regular_mesh());
    }

    #[test]
    #[should_panic(expected = "cell contains more than two triangles")]
    fn rejects_repeated_face() {
        let mut mesh = regular_mesh();
        let triangle = mesh.faces[..3].to_vec();
        for face in mesh.faces.chunks_exact_mut(3) {
            face.copy_from_slice(&triangle);
        }
        check_mesh(&mesh);
    }

    #[test]
    #[should_panic(expected = "cell must contain two complementary triangles")]
    fn rejects_two_copies_of_one_half_cell() {
        let mut mesh = regular_mesh();
        mesh.faces.copy_within(..3, 3);
        check_mesh(&mesh);
    }

    #[test]
    #[should_panic(expected = "UV lattice vertex")]
    fn rejects_nonuniform_lattice() {
        let mut mesh = regular_mesh();
        // Preserve winding and connectivity while moving an entire row.
        for uv in mesh.uvs.chunks_exact_mut(2).skip(NV).take(NV) {
            uv[0] = 0.25;
        }
        check_mesh(&mesh);
    }
}
