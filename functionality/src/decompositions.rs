use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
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
        let chunk_size = ((matrix_size - i + num_threads - 1) / num_threads).max(1);

        thread::scope(|s| {
            for (chunk_idx, chunk) in u_row_slice.chunks_mut(chunk_size).enumerate() {
                let k_offset = i + chunk_idx * chunk_size;
                let u_prev_ref = &u_prev;
                let matrix_ref = &matrix;
                let l_row_ref = l_row_i;

                s.spawn(move || {
                    for (local_k, u_val) in chunk.iter_mut().enumerate() {
                        let k = k_offset + local_k;
                        let mut sum_u = 0.0;
                        for j in 0..i {
                            sum_u += l_row_ref[j] * u_prev_ref[j][k];
                        }
                        *u_val = matrix_ref[i][k] - sum_u;
                    }
                });
            }
        });

        lower_matrix[i][i] = 1.0;

        let pivot = u_row_i[i];

        let l_tail = &mut lower_matrix[i + 1..matrix_size];
        if !l_tail.is_empty() {
            let row_chunk_size = ((l_tail.len() + num_threads - 1) / num_threads).max(1);

            thread::scope(|s| {
                for (chunk_idx, row_chunk) in l_tail.chunks_mut(row_chunk_size).enumerate() {
                    let k_offset = i + 1 + chunk_idx * row_chunk_size;
                    let u_prev_ref = &u_prev;
                    let matrix_ref = &matrix;

                    s.spawn(move || {
                        for (local_idx, l_row_k) in row_chunk.iter_mut().enumerate() {
                            let k = k_offset + local_idx;
                            let mut sum_l = 0.0;
                            for j in 0..i {
                                sum_l += l_row_k[j] * u_prev_ref[j][i];
                            }
                            l_row_k[i] = (matrix_ref[k][i] - sum_l) / pivot;
                        }
                    });
                }
            });
        }
    }

    (lower_matrix, upper_matrix)
}

pub fn run_cooperative_lu(exe: &str, matrix: &[Vec<f64>], num_procs: usize) {
    let n = matrix.len();
    let chunk = (n + num_procs - 1) / num_procs;

    let mut children = Vec::new();
    let mut stdin_pipes = Vec::new();
    let mut stdout_readers = Vec::new();

    for p in 0..num_procs {
        let r_start = p * chunk;
        let r_end = ((p + 1) * chunk).min(n);
        if r_start >= r_end {
            continue;
        }
        let mut child = Command::new(exe)
            .args([
                "--coop-worker",
                &n.to_string(),
                &r_start.to_string(),
                &r_end.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn failed");

        let mut stdin = child.stdin.take().unwrap();
        for i in r_start..r_end {
            let line: String = matrix[i]
                .iter()
                .map(|v| format!("{:.17e}", v))
                .collect::<Vec<_>>()
                .join(" ");
            writeln!(stdin, "{}", line).unwrap();
        }
        stdin.flush().unwrap();

        let stdout = child.stdout.take().unwrap();
        stdin_pipes.push(stdin);
        stdout_readers.push(BufReader::new(stdout));
        children.push((child, r_start, r_end));
    }

    for i in 0..n {
        let mut u_row_line = String::new();
        let owner = children
            .iter()
            .position(|&(_, s, e)| i >= s && i < e)
            .unwrap();

        stdout_readers[owner].read_line(&mut u_row_line).unwrap();
        for w in stdin_pipes.iter_mut() {
            writeln!(w, "{}", u_row_line.trim()).unwrap();
            w.flush().unwrap();
        }

        let mut full_col: Vec<(usize, f64)> = Vec::new();
        for r in stdout_readers.iter_mut() {
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            let parts: Vec<&str> = line.split_whitespace().collect();
            let mut idx = 2;
            while idx + 1 < parts.len() {
                let k: usize = parts[idx].parse().unwrap();
                let v: f64 = parts[idx + 1].parse().unwrap();
                full_col.push((k, v));
                idx += 2;
            }
        }

        let mut col_line = format!("L_COL_ALL {} ", i);
        for (k, v) in &full_col {
            col_line.push_str(&format!("{} {:.17e} ", k, v));
        }
        for w in stdin_pipes.iter_mut() {
            writeln!(w, "{}", col_line).unwrap();
            w.flush().unwrap();
        }
    }

    for (mut c, _, _) in children {
        c.wait().unwrap();
    }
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
