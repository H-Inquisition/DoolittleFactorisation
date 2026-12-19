use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use functionality::decompositions::lu_decomposition_sequential;
use functionality::helpers::generate_matrix;
use std::hint::black_box;

fn doolittle_bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("lu_decomposition");
    for size in [1500] {
        let matrix = generate_matrix(size, 1);
        group.bench_with_input(BenchmarkId::from_parameter(size), &matrix, |b, m| {
            b.iter(|| {
                let (l, u) = lu_decomposition_sequential(black_box(m));
                black_box((l, u))
            });
        });
    }
    group.finish();
}

criterion_group!(benches, doolittle_bench);
criterion_main!(benches);
