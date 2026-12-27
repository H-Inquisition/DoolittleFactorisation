use functionality::decompositions::{
    lu_decomposition_processes, lu_decomposition_sequential, lu_decomposition_threads,
};
use functionality::helpers::{frobenius_norm, generate_matrix};
use mpi::traits::*;
use std::env;
use std::process::exit;
use std::thread;
use std::time::Instant;

const USAGE: &str = "Usage:
  DoolittleFactorisation seq <n>
  DoolittleFactorisation threads <n> <number_of_threads>
  mpirun -n <number_of_processes> DoolittleFactorisation mpi <n>";

fn main() {
    let args: Vec<String> = env::args().collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();

    match args[1..] {
        ["seq", n] => run_sequential(parse_number(n)),
        ["threads", n, p] => run_threads(parse_number(n), parse_number(p)),
        ["mpi", n] => run_processes(parse_number(n)),
        _ => usage_error(),
    }
}

fn run_sequential(n: usize) {
    let matrix = generate_matrix(n);

    let start = Instant::now();
    let (lower, upper) = lu_decomposition_sequential(&matrix);
    let time = start.elapsed().as_secs_f64();

    report("seq", None, time, &matrix, &lower, &upper);
}

fn run_threads(n: usize, num_threads: usize) {
    let matrix = generate_matrix(n);

    let start = Instant::now();
    let (lower, upper) = lu_decomposition_threads(&matrix, num_threads);
    let time = start.elapsed().as_secs_f64();

    report("threads", Some(num_threads), time, &matrix, &lower, &upper);
}

fn run_processes(n: usize) {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let rank = world.rank();

    let mut matrix = if rank == 0 {
        generate_matrix(n)
    } else {
        vec![vec![0.0; n]; n]
    };
    let root = world.process_at_rank(0);
    for row in matrix.iter_mut() {
        root.broadcast_into(&mut row[..]);
    }

    // Wszystkie procesy zaczynają razem; proces 0 kończy ostatni, bo zbiera L.
    world.barrier();
    let start = Instant::now();
    let (lower, upper) = lu_decomposition_processes(&matrix, &world);
    let time = start.elapsed().as_secs_f64();

    if rank == 0 {
        report("mpi", Some(world.size() as usize), time, &matrix, &lower, &upper);
    }
}

fn report(
    version: &str,
    p: Option<usize>,
    time: f64,
    matrix: &[Vec<f64>],
    lower: &[Vec<f64>],
    upper: &[Vec<f64>],
) {
    let check_threads = thread::available_parallelism().map_or(1, |p| p.get());
    let residual = frobenius_norm(matrix, lower, upper, check_threads);
    let n = matrix.len();
    println!("Version: {version}");
    println!("Matrix size: {n}");
    if let Some(p) = p {
        match version {
            "mpi" => println!("Number of processes: {p}"),
            "threads" => println!("Number of threads: {p}"),
            "seq" => {},
            _ => usage_error(),
        };
    }
    println!("Factorisation time: {time:.6}");
    println!("Residual Norm: {residual:.3e}");
}

fn parse_number(text: &str) -> usize {
    match text.parse::<usize>() {
        Ok(value) if value > 0 => value,
        _ => usage_error(),
    }
}

fn usage_error() -> ! {
    eprintln!("{USAGE}");
    exit(1);
}
