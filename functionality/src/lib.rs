use rand::RngExt;

pub fn generate_matrix(size: usize) -> Vec<Vec<f64>> {
    let mut rng = rand::rng();
    (0..size)
        .map(|_| (0..size).map(|_| rng.random_range(-100.0..100.0)).collect())
        .collect()
}

pub fn lu_decomposition(matrix: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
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

#[cfg(test)]
mod tests {
    use crate::lu_decomposition;

    #[test]
    fn lu_decomposition_for_3_by_3_matrix() {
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
        
        let (actual_lower_matrix, actual_upper_matrix) = lu_decomposition(&input_matrix);
        assert_eq!(actual_lower_matrix, expected_lower_matrix);
        assert_eq!(actual_upper_matrix, expected_upper_matrix);
    }
}
