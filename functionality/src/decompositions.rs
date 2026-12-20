use std::thread;
use mpi::traits::*;
use mpi::datatype::PartitionMut;
use mpi::Count;
use mpi::topology::SimpleCommunicator;

pub fn lu_decomposition_sequential(matrix: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let matrix_size = matrix.len();
    let mut lower_matrix = vec![vec![0.0; matrix_size]; matrix_size];
    let mut upper_matrix = vec![vec![0.0; matrix_size]; matrix_size];

    for i in 0..matrix_size {
        for k in i..matrix_size {
            let mut sum_u = 0.0;
            for j in 0..i {
                sum_u += lower_matrix[i][j] * upper_matrix[j][k];
            }
            upper_matrix[i][k] = matrix[i][k] - sum_u;
            if i == k {
                lower_matrix[i][i] = 1.0;
            } else {
                let mut sum_l = 0.0;
                for j in 0..i {
                    sum_l += lower_matrix[k][j] * upper_matrix[j][i];
                }
                lower_matrix[k][i] = (matrix[k][i] - sum_l) / upper_matrix[i][i];
            }
        }
    }

    (lower_matrix, upper_matrix)
}

pub fn lu_decomposition_threads(
    matrix: &[Vec<f64>],
    num_threads: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let matrix_size = matrix.len();
    let mut lower_matrix = vec![vec![0.0; matrix_size]; matrix_size];
    let mut upper_matrix = vec![vec![0.0; matrix_size]; matrix_size];

    for i in 0..matrix_size {
        let (u_prev, u_rest) = upper_matrix.split_at_mut(i);
        let u_row_i = &mut u_rest[0];
        let l_row_i = &lower_matrix[i];

        let u_row_slice = &mut u_row_i[i..matrix_size];
        let chunk_size = (matrix_size - i).div_ceil(num_threads);

        thread::scope(|s| {
            for (chunk_idx, chunk) in u_row_slice.chunks_mut(chunk_size).enumerate() {
                let k_offset = i + chunk_idx * chunk_size;
                let u_prev_ref = &u_prev;

                s.spawn(move || {
                    for (local_k, u_val) in chunk.iter_mut().enumerate() {
                        let k = k_offset + local_k;
                        let mut sum = 0.0;
                        u_prev_ref
                            .iter()
                            .zip(l_row_i[..i].iter())
                            .for_each(|(u, l)| sum += l * u[k]);
                        *u_val = matrix[i][k] - sum;
                    }
                });
            }
        });

        lower_matrix[i][i] = 1.0;

        let pivot = u_row_i[i];

        let l_tail = &mut lower_matrix[i + 1..matrix_size];
        if !l_tail.is_empty() {
            let row_chunk_size = l_tail.len().div_ceil(num_threads);

            thread::scope(|s| {
                for (chunk_idx, row_chunk) in l_tail.chunks_mut(row_chunk_size).enumerate() {
                    let k_offset = i + 1 + chunk_idx * row_chunk_size;
                    let u_prev_ref = &u_prev;

                    s.spawn(move || {
                        for (local_k, l_row_k) in row_chunk.iter_mut().enumerate() {
                            let k = k_offset + local_k;
                            let mut sum = 0.0;
                            u_prev_ref
                                .iter()
                                .zip(l_row_k[..i].iter())
                                .for_each(|(u, l)| sum += l * u[i]);
                            l_row_k[i] = (matrix[k][i] - sum) / pivot;
                        }
                    });
                }
            });
        }
    }

    (lower_matrix, upper_matrix)
}

pub fn lu_decomposition_processes(
    matrix: &[Vec<f64>],
    world: SimpleCommunicator,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let rank = world.rank() as usize;
    let size = world.size() as usize;

    let n = matrix.len();

    // 1D row distribution: rank p owns global rows [r_start, r_end)
    let rows_per_rank = (n + size - 1) / size;
    let r_start = (rank * rows_per_rank).min(n);
    let r_end = ((rank + 1) * rows_per_rank).min(n);
    let local_rows = r_end - r_start;

    // Local A (owned rows), local L (owned rows), replicated U (all rows)
    let mut a = vec![vec![0.0f64; n]; local_rows];
    let mut l = vec![vec![0.0f64; n]; local_rows];
    let mut u = vec![vec![0.0f64; n]; n];

    // Scatter rows from rank 0 to owners
    if rank == 0 {
        for p in 0..size {
            let ps = (p * rows_per_rank).min(n);
            let pe = ((p + 1) * rows_per_rank).min(n);
            if p == 0 {
                for (li, gi) in (ps..pe).enumerate() {
                    a[li].copy_from_slice(&matrix[gi]);
                }
            } else if ps < pe {
                let dst = world.process_at_rank(p as i32);
                for gi in ps..pe {
                    dst.send(&matrix[gi][..]);
                }
            }
        }
    } else if local_rows > 0 {
        let src = world.process_at_rank(0);
        for li in 0..local_rows {
            src.receive_into(&mut a[li][..]);
        }
    }

    // Per-rank row counts for variable-count all-gather
    let mut counts: Vec<Count> = Vec::with_capacity(size);
    let mut displs: Vec<Count> = Vec::with_capacity(size);
    let mut acc: Count = 0;
    for p in 0..size {
        let ps = (p * rows_per_rank).min(n);
        let pe = ((p + 1) * rows_per_rank).min(n);
        let c = (pe - ps) as Count;
        counts.push(c);
        displs.push(acc);
        acc += c;
    }

    let mut u_row = vec![0.0f64; n];
    let mut l_col = vec![0.0f64; n];

    for k in 0..n {
        let owner = k / rows_per_rank;

        // 1. Owner computes U[k][k..n] and broadcasts
        if rank == owner {
            let lk = k - r_start;
            l[lk][k] = 1.0;
            for j in k..n {
                u[k][j] = a[lk][j];
                u_row[j] = u[k][j];
            }
        }
        world
            .process_at_rank(owner as i32)
            .broadcast_into(&mut u_row[..]);

        // 2. Every rank stores the broadcast U row (owner already did)
        if rank != owner {
            for j in k..n {
                u[k][j] = u_row[j];
            }
        }

        let pivot = u_row[k];
        assert!(
            pivot.abs() > 1e-14,
            "zero pivot at k={k} (pivot={pivot}) — no pivoting in this solver"
        );

        // 3. Each rank computes L column entries for its owned rows > k
        let mut l_frag = vec![0.0f64; local_rows];
        for li in 0..local_rows {
            let gi = r_start + li;
            if gi > k {
                l[li][k] = a[li][k] / pivot;
                l_frag[li] = l[li][k];
            }
        }

        // 4. All-gather L column fragments so every rank has the full column
        {
            let mut part = PartitionMut::new(&mut l_col[..], counts.clone(), &displs[..]);
            world.all_gather_varcount_into(&l_frag[..], &mut part);
        }

        // 5. Trailing update on owned rows: A[i][j] -= L[i][k] * U[k][j]
        for li in 0..local_rows {
            let gi = r_start + li;
            if gi > k {
                let lik = l_col[gi];
                for j in k + 1..n {
                    a[li][j] -= lik * u_row[j];
                }
            }
        }
    }

    // Gather L and U onto rank 0
    let (mut lower, mut upper) = (Vec::new(), Vec::new());

    if rank == 0 {
        lower = vec![vec![0.0f64; n]; n];
        upper = u.clone();

        for li in 0..local_rows {
            lower[r_start + li].copy_from_slice(&l[li]);
        }

        for p in 1..size {
            let ps = (p * rows_per_rank).min(n);
            let pe = ((p + 1) * rows_per_rank).min(n);
            let src = world.process_at_rank(p as i32);
            for gi in ps..pe {
                src.receive_into(&mut lower[gi][..]);
            }
        }
    } else if local_rows > 0 {
        let dst = world.process_at_rank(0);
        for li in 0..local_rows {
            dst.send(&l[li][..]);
        }
    }

    (lower, upper)
}

#[cfg(test)]
mod tests {
    use crate::decompositions::{lu_decomposition_processes, lu_decomposition_sequential, lu_decomposition_threads};

    #[test]
    fn lu_decomposition_sequential_for_3_by_3_matrix() {
        let input_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![2.5, 3.0, -8.0],
            vec![6.0, 2.0, -4.0],
        ];
        let expected_lower_matrix = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.5, 1.0, 0.0],
            vec![1.2, 12.8, 1.0],
        ];
        let expected_upper_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![0.0, -0.5, -6.5],
            vec![0.0, 0.0, 82.8],
        ];

        let (actual_lower_matrix, actual_upper_matrix) = lu_decomposition_sequential(&input_matrix);
        assert_eq!(actual_lower_matrix, expected_lower_matrix);
        assert_eq!(actual_upper_matrix, expected_upper_matrix);
    }

    #[test]
    fn lu_decomposition_threads_for_3_by_3_matrix() {
        let input_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![2.5, 3.0, -8.0],
            vec![6.0, 2.0, -4.0],
        ];
        let expected_lower_matrix = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.5, 1.0, 0.0],
            vec![1.2, 12.8, 1.0],
        ];
        let expected_upper_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![0.0, -0.5, -6.5],
            vec![0.0, 0.0, 82.8],
        ];

        let (actual_lower_matrix, actual_upper_matrix) = lu_decomposition_threads(&input_matrix, 2);
        assert_eq!(actual_lower_matrix, expected_lower_matrix);
        assert_eq!(actual_upper_matrix, expected_upper_matrix);
    }

    #[test]
    fn lu_decomposition_processes_for_3_by_3_matrix() {
        let input_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![2.5, 3.0, -8.0],
            vec![6.0, 2.0, -4.0],
        ];
        let expected_lower_matrix = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.5, 1.0, 0.0],
            vec![1.2, 12.8, 1.0],
        ];
        let expected_upper_matrix = vec![
            vec![5.0, 7.0, -3.0],
            vec![0.0, -0.5, -6.5],
            vec![0.0, 0.0, 82.8],
        ];

        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let (actual_lower_matrix, actual_upper_matrix) = lu_decomposition_processes(&input_matrix, world);
        assert_eq!(actual_lower_matrix, expected_lower_matrix);
        assert_eq!(actual_upper_matrix, expected_upper_matrix);
    }
}
