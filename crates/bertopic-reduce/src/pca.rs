//! Principal component analysis, implementing `bertopic_core::Reducer`.
//!
//! The components are the top eigenvectors of the sample covariance matrix, found by
//! cyclic Jacobi rotations (in-crate, so there is no linear-algebra dependency). Each
//! component is signed so that its largest-magnitude entry is positive, which is
//! scikit-learn's `svd_flip` convention for `PCA`; the signs then agree with sklearn.

use bertopic_core::{Error, Matrix, Reducer, Result};

/// Principal component analysis to `n_components` dimensions.
///
/// Centres the data on its mean, projects onto the top components, and places new
/// points with `transform` by the same centring and projection.
#[derive(Clone, Debug)]
pub struct Pca {
    n_components: usize,
    fitted: Option<Fitted>,
}

#[derive(Clone, Debug)]
struct Fitted {
    mean: Vec<f64>,
    /// `n_components` rows of `n_features` values, each a unit vector.
    components: Vec<Vec<f64>>,
    /// The variance of the data along each component (sample variance, n - 1).
    explained_variance: Vec<f64>,
}

impl Pca {
    /// A PCA that keeps `n_components` components.
    pub fn new(n_components: usize) -> Pca {
        Pca {
            n_components,
            fitted: None,
        }
    }

    /// The fitted components as rows, or `None` before fitting.
    pub fn components(&self) -> Option<&[Vec<f64>]> {
        self.fitted.as_ref().map(|f| f.components.as_slice())
    }

    /// The per-feature mean subtracted before projecting, or `None` before fitting.
    pub fn mean(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|f| f.mean.as_slice())
    }

    /// The variance along each kept component, or `None` before fitting.
    pub fn explained_variance(&self) -> Option<&[f64]> {
        self.fitted
            .as_ref()
            .map(|f| f.explained_variance.as_slice())
    }

    fn fit(&mut self, x: &Matrix) -> Result<()> {
        let (n, d) = (x.rows(), x.cols());
        if self.n_components == 0 || self.n_components > d.min(n) {
            return Err(Error::Param(format!(
                "n_components {} must be between 1 and min(rows {n}, features {d})",
                self.n_components
            )));
        }
        if n < 2 {
            return Err(Error::Param("PCA needs at least two rows".into()));
        }
        let mut mean = vec![0.0f64; d];
        for row in x.iter_rows() {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        mean.iter_mut().for_each(|m| *m /= n as f64);

        // Sample covariance, upper triangle then mirrored.
        let mut cov = vec![0.0f64; d * d];
        let mut centred = vec![0.0f64; d];
        for row in x.iter_rows() {
            for (c, (&v, &m)) in centred.iter_mut().zip(row.iter().zip(&mean)) {
                *c = f64::from(v) - m;
            }
            for a in 0..d {
                let ca = centred[a];
                for b in a..d {
                    cov[a * d + b] += ca * centred[b];
                }
            }
        }
        let denom = (n - 1) as f64;
        for a in 0..d {
            for b in a..d {
                let v = cov[a * d + b] / denom;
                cov[a * d + b] = v;
                cov[b * d + a] = v;
            }
        }

        let (values, vectors) = symmetric_eigen(cov, d);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));

        let mut components = Vec::with_capacity(self.n_components);
        let mut explained_variance = Vec::with_capacity(self.n_components);
        for &k in order.iter().take(self.n_components) {
            let mut comp: Vec<f64> = (0..d).map(|i| vectors[i * d + k]).collect();
            // svd_flip: the largest-magnitude entry of each component is positive.
            let (_, big) = comp
                .iter()
                .enumerate()
                .fold((0.0f64, 0usize), |(best, bi), (i, v)| {
                    if v.abs() > best {
                        (v.abs(), i)
                    } else {
                        (best, bi)
                    }
                });
            if comp[big] < 0.0 {
                comp.iter_mut().for_each(|v| *v = -*v);
            }
            components.push(comp);
            explained_variance.push(values[k].max(0.0));
        }
        self.fitted = Some(Fitted {
            mean,
            components,
            explained_variance,
        });
        Ok(())
    }
}

impl Reducer for Pca {
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        self.fit(x)?;
        self.transform(x)
    }

    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let f = self.fitted.as_ref().ok_or(Error::NotFitted("Pca"))?;
        let d = f.mean.len();
        if x.cols() != d {
            return Err(Error::Shape(format!(
                "PCA was fitted on {d} features, got {}",
                x.cols()
            )));
        }
        let k = f.components.len();
        let mut out = Vec::with_capacity(x.rows() * k);
        let mut centred = vec![0.0f64; d];
        for row in x.iter_rows() {
            for (c, (&v, &m)) in centred.iter_mut().zip(row.iter().zip(&f.mean)) {
                *c = f64::from(v) - m;
            }
            for comp in &f.components {
                let dot: f64 = comp.iter().zip(&centred).map(|(a, b)| a * b).sum();
                out.push(dot as f32);
            }
        }
        Matrix::new(x.rows(), k, out)
    }
}

/// Eigen-decomposition of a symmetric `n x n` matrix (row-major). Returns the
/// eigenvalues, and the eigenvectors as the columns of a row-major `n x n` matrix
/// (column `k` is the eigenvector for value `k`).
///
/// Householder reduction to tridiagonal form, then the implicit QL algorithm (the
/// EISPACK `tred2` and `tql2` routines, as in JAMA's `EigenvalueDecomposition`).
fn symmetric_eigen(a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = a;
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    if n == 0 {
        return (d, v);
    }
    tred2(&mut v, n, &mut d, &mut e);
    tql2(&mut v, n, &mut d, &mut e);
    (d, v)
}

/// Householder reduction of the symmetric matrix `v` to tridiagonal form, with the
/// accumulated transformations left in `v`.
fn tred2(v: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64]) {
    let ix = |i: usize, j: usize| i * n + j;
    d[..n].copy_from_slice(&v[(n - 1) * n..]);
    for i in (1..n).rev() {
        let mut scale = 0.0f64;
        let mut h = 0.0f64;
        scale += d[..i].iter().map(|x| x.abs()).sum::<f64>();
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[ix(i - 1, j)];
                v[ix(i, j)] = 0.0;
                v[ix(j, i)] = 0.0;
            }
        } else {
            for x in &mut d[..i] {
                *x /= scale;
                h += *x * *x;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].iter_mut().for_each(|x| *x = 0.0);
            for j in 0..i {
                f = d[j];
                v[ix(j, i)] = f;
                g = e[j] + v[ix(j, j)] * f;
                for k in j + 1..i {
                    g += v[ix(k, j)] * d[k];
                    e[k] += v[ix(k, j)] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[ix(k, j)] -= f * e[k] + g * d[k];
                }
                d[j] = v[ix(i - 1, j)];
                v[ix(i, j)] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[ix(n - 1, i)] = v[ix(i, i)];
        v[ix(i, i)] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[ix(k, i + 1)] / h;
            }
            for j in 0..=i {
                let g: f64 = (0..=i).map(|k| v[ix(k, i + 1)] * v[ix(k, j)]).sum();
                for k in 0..=i {
                    v[ix(k, j)] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[ix(k, i + 1)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[ix(n - 1, j)];
        v[ix(n - 1, j)] = 0.0;
    }
    v[ix(n - 1, n - 1)] = 1.0;
    e[0] = 0.0;
}

/// Implicit QL iterations on the tridiagonal matrix (`d`, `e`), accumulating the
/// rotations into `v`. On return `d` holds the eigenvalues.
fn tql2(v: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64]) {
    let ix = |i: usize, j: usize| i * n + j;
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0f64;
    let mut tst1 = 0.0f64;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in d.iter_mut().take(n).skip(l + 2) {
                    *x -= h;
                }
                f += h;

                p = d[m];
                let mut c = 1.0f64;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        let hk = v[ix(k, i + 1)];
                        v[ix(k, i + 1)] = s * v[ix(k, i)] + c * hk;
                        v[ix(k, i)] = c * v[ix(k, i)] - s * hk;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 || iter >= 1000 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_reconstructs_the_matrix() {
        let n = 4;
        let a = vec![
            4.0, 1.0, 0.5, 0.0, //
            1.0, 3.0, 0.2, 0.1, //
            0.5, 0.2, 2.0, 0.3, //
            0.0, 0.1, 0.3, 1.0,
        ];
        let (values, v) = symmetric_eigen(a.clone(), n);
        for i in 0..n {
            for j in 0..n {
                let rebuilt: f64 = (0..n)
                    .map(|k| v[i * n + k] * values[k] * v[j * n + k])
                    .sum();
                assert!((rebuilt - a[i * n + j]).abs() < 1e-10, "({i},{j})");
                let orthonormal: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((orthonormal - want).abs() < 1e-10, "columns {i},{j}");
            }
        }
    }

    #[test]
    fn recovers_a_line_and_projects_onto_it() {
        // Points on the line y = 2x, plus a little noise in the other direction.
        let rows: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                let t = i as f32 - 9.5;
                vec![t, 2.0 * t + if i % 2 == 0 { 0.01 } else { -0.01 }]
            })
            .collect();
        let x = Matrix::from_rows(&rows).unwrap();
        let mut pca = Pca::new(1);
        let z = pca.fit_transform(&x).unwrap();
        let c = &pca.components().unwrap()[0];
        let norm = (c[0] * c[0] + c[1] * c[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        assert!((c[1] / c[0] - 2.0).abs() < 1e-2, "direction {c:?}");
        assert!(c[0] > 0.0, "largest entry must be positive");
        // Projections are spread out in the same order as the points.
        assert!(z.row(0)[0] < z.row(19)[0]);
        // A new point on the line projects to its distance along it.
        let new = pca
            .transform(&Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap())
            .unwrap();
        assert!((new.row(0)[0] - (1.0 * c[0] + 2.0 * c[1]) as f32).abs() < 1e-4);
    }

    #[test]
    fn rejects_bad_shapes_and_unfitted_use() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 7.0]]).unwrap();
        assert!(matches!(
            Pca::new(0).fit_transform(&x),
            Err(Error::Param(_))
        ));
        assert!(matches!(
            Pca::new(3).fit_transform(&x),
            Err(Error::Param(_))
        ));
        assert!(matches!(
            Pca::new(1).transform(&x),
            Err(Error::NotFitted("Pca"))
        ));
        let mut pca = Pca::new(1);
        pca.fit_transform(&x).unwrap();
        let wide = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
        assert!(matches!(pca.transform(&wide), Err(Error::Shape(_))));
    }
}
