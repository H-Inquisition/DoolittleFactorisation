use approx::assert_relative_eq;
use functionality::decompositions::{lu_decomposition_processes, lu_decomposition_sequential, lu_decomposition_threads};
use functionality::helpers::{frobenius_norm, generate_matrix};
use std::time::Instant;
use mpi::topology::SimpleCommunicator;
use mpi::traits::{Communicator, Root};

const MATRIX_SIZE: usize = 2000;
const EPSILON: f64 = 1e-5;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank();
    let size = world.size() as usize;

    let mut input_matrix = if rank == 0 {
        println!("Max Nr Threads: {}", size);
        println!("MPI size: {}", size);
        generate_matrix(MATRIX_SIZE, size)
    } else {
        vec![vec![0.0; MATRIX_SIZE]; MATRIX_SIZE]
    };

    let root = world.process_at_rank(0);
    for row in input_matrix.iter_mut() {
        root.broadcast_into(row);
    }

    if rank == 0 {
        run_threads(&input_matrix, size);
        run_sequential(&input_matrix, size);
    }
    run_processes(&input_matrix, world, size)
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

fn run_processes(input_matrix: &[Vec<f64>], world: SimpleCommunicator, size: usize) {
    let rank = world.rank();
    let start = Instant::now();
    let (lower_matrix, upper_matrix) = lu_decomposition_processes(input_matrix, world);
    if rank == 0 {
        println!("Processes Elapsed: {:?}", start.elapsed());
        assert_relative_eq!(
            frobenius_norm(input_matrix, &lower_matrix, &upper_matrix, size),
            0.0,
            epsilon = EPSILON
        );
    }
}
