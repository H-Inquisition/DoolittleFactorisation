use std::thread;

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

#[cfg(test)]
mod tests {
    use crate::decompositions::{lu_decomposition_sequential, lu_decomposition_threads};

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
}
