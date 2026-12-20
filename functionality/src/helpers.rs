use rand::RngExt;
use std::thread;

pub fn generate_matrix(size: usize, num_threads: usize) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; size]; size];
    let chunk_size = size.div_ceil(num_threads);

    thread::scope(|_| {
        for chunk in matrix.chunks_mut(chunk_size) {
            let mut rng = rand::rng();
            for row in chunk {
                for val in row.iter_mut() {
                    *val = rng.random_range(-100..100) as f64;
                }
            }
        }
    });

    matrix
}

pub fn frobenius_norm(
    input_matrix: &[Vec<f64>],
    l_matrix: &[Vec<f64>],
    u_matrix: &[Vec<f64>],
    num_threads: usize,
) -> f64 {
    let matrix_size = input_matrix.len();
    if matrix_size == 0 {
        return 0.0;
    }

    let chunk_size = matrix_size.div_ceil(num_threads);

    let partial_sums = thread::scope(|s| {
        let mut handles = Vec::new();

        for (chunk_idx, rows) in (0..matrix_size)
            .collect::<Vec<_>>()
            .chunks(chunk_size)
            .enumerate()
        {
            let start_row = chunk_idx * chunk_size;
            let end_row = (start_row + rows.len()).min(matrix_size);

            handles.push(s.spawn(move || {
                let mut local_sum = 0.0;
                for i in start_row..end_row {
                    for j in 0..matrix_size {
                        let mut lu = 0.0;
                        for k in 0..matrix_size {
                            lu += l_matrix[i][k] * u_matrix[k][j];
                        }
                        local_sum += (lu - input_matrix[i][j]).powi(2);
                    }
                }
                local_sum
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().expect("Associated thread does not call panic."))
            .collect::<Vec<f64>>()
    });
    partial_sums.into_iter().sum::<f64>().sqrt()
}
