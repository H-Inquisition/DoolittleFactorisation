use approx::assert_relative_eq;
use functionality::decompositions::{
    lu_decomposition_sequential, lu_decomposition_threads, run_cooperative_lu,
};
use functionality::helpers::{frobenius_norm, generate_matrix};
use std::env;
use std::io::{BufRead, Write};
use std::thread;
use std::time::Instant;

const MATRIX_SIZE: usize = 3000;

fn main() {
    let max_num_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    println!("Max Nr Threads: {}", max_num_threads);

    let input_matrix = generate_matrix(MATRIX_SIZE, max_num_threads);

    let start = Instant::now();
    let (lower_matrix, upper_matrix) = lu_decomposition_sequential(&input_matrix);
    println!("Sequential Elapsed: {:?}", start.elapsed());
    assert_relative_eq!(
        frobenius_norm(&input_matrix, &lower_matrix, &upper_matrix, max_num_threads),
        0.0,
        epsilon = 1e-5
    );

    let start = Instant::now();
    let (lower_matrix, upper_matrix) = lu_decomposition_threads(&input_matrix, max_num_threads);
    println!("Threads Elapsed: {:?}", start.elapsed());
    assert_relative_eq!(
        frobenius_norm(&input_matrix, &lower_matrix, &upper_matrix, max_num_threads),
        0.0,
        epsilon = 1e-5
    );

    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("coordinator");

    match mode {
        "--coop-worker" => run_worker(&args),
        "coordinator" => {
            let exe = env::current_exe().expect("current_exe failed");
            let exe = exe.to_str().unwrap();
            let start = Instant::now();
            run_cooperative_lu(exe, &input_matrix, max_num_threads);
            eprintln!("coordinator wall time: {:?}", start.elapsed());
        }
        other => {
            eprintln!(
                "unknown mode: {} (use `coordinator <n> <procs>` or `--coop-worker ...`)",
                other
            );
            std::process::exit(1);
        }
    }
}

fn run_worker(args: &[String]) {
    // args: ["prog", "--coop-worker", n, r_start, r_end]
    let n: usize = args[2].parse().unwrap();
    let r_start: usize = args[3].parse().unwrap();
    let r_end: usize = args[4].parse().unwrap();

    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout();

    // Initial matrix rows owned by this worker (sent by coordinator before loop)
    let mut matrix = vec![vec![0.0; n]; n];
    for i in r_start..r_end {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        matrix[i] = line
            .split_whitespace()
            .map(|s| s.parse::<f64>().unwrap())
            .collect();
    }

    let mut l = vec![vec![0.0; n]; n];
    let mut u = vec![vec![0.0; n]; n];

    for i in 0..n {
        // 1. If we own row i, compute and send U_ROW
        if r_start <= i && i < r_end {
            l[i][i] = 1.0;
            for k in i..n {
                let mut sum_u = 0.0;
                for j in 0..i {
                    sum_u += l[i][j] * u[j][k];
                }
                u[i][k] = matrix[i][k] - sum_u;
            }
            let mut line = format!("U_ROW {} ", i);
            for k in i..n {
                line.push_str(&format!("{:.17e} ", u[i][k]));
            }
            writeln!(stdout, "{}", line).unwrap();
            stdout.flush().unwrap();
        }

        // 2. Every worker reads the broadcast U_ROW
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            parts[0], "U_ROW",
            "protocol error: expected U_ROW, got {:?}",
            line
        );
        let row_i: usize = parts[1].parse().unwrap();
        for (idx, val) in parts[2..].iter().enumerate() {
            u[row_i][idx + row_i] = val.parse().unwrap();
        }

        // 3. Compute our part of column i of L (rows k in max(i+1, r_start)..r_end)
        let mut col_line = format!("L_COL_PART {} ", i);
        let start_k = (i + 1).max(r_start);
        for k in start_k..r_end {
            let mut sum_l = 0.0;
            for j in 0..i {
                sum_l += l[k][j] * u[j][i];
            }
            l[k][i] = (matrix[k][i] - sum_l) / u[i][i];
            col_line.push_str(&format!("{} {:.17e} ", k, l[k][i]));
        }
        writeln!(stdout, "{}", col_line).unwrap();
        stdout.flush().unwrap();

        // 4. Every worker reads the broadcast L_COL_ALL
        let mut col_in = String::new();
        reader.read_line(&mut col_in).unwrap();
        let cparts: Vec<&str> = col_in.split_whitespace().collect();
        assert_eq!(
            cparts[0], "L_COL_ALL",
            "protocol error: expected L_COL_ALL, got {:?}",
            col_in
        );
        let mut idx = 2;
        while idx + 1 < cparts.len() {
            let k: usize = cparts[idx].parse().unwrap();
            let v: f64 = cparts[idx + 1].parse().unwrap();
            l[k][i] = v;
            idx += 2;
        }
    }
}
