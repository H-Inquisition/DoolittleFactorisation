use approx::assert_relative_eq;
use functionality::decompositions::{lu_decomposition_sequential, lu_decomposition_threads};
use functionality::helpers::{frobenius_norm, generate_matrix};
use std::thread;
use std::time::Instant;

const MATRIX_SIZE: usize = 200;
const EPSILON: f64 = 1e-8;

fn main() {
    let max_num_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    println!("Max Nr Threads: {}", max_num_threads);

    let input_matrix = generate_matrix(MATRIX_SIZE, max_num_threads);
    run_threads(&input_matrix, max_num_threads);
    run_sequential(&input_matrix, max_num_threads);
}

fn run_threads(input_matrix: &[Vec<f64>], num_threads: usize) {
    let start = Instant::now();
    let (lower_matrix, upper_matrix) = lu_decomposition_threads(input_matrix, num_threads);
    println!("Threads Elapsed: {:?}", start.elapsed());
    assert_relative_eq!(
        frobenius_norm(input_matrix, &lower_matrix, &upper_matrix, num_threads),
        0.0,
        epsilon = EPSILON
    );
}

fn run_sequential(input_matrix: &[Vec<f64>], num_threads: usize) {
    let start = Instant::now();
    let (lower_matrix, upper_matrix) = lu_decomposition_sequential(input_matrix);
    println!("Sequential Elapsed: {:?}", start.elapsed());
    assert_relative_eq!(
        frobenius_norm(input_matrix, &lower_matrix, &upper_matrix, num_threads),
        0.0,
        epsilon = EPSILON
    );
}
