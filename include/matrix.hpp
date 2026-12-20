#pragma once

#include <stddef.h>
#include <span>

// Macierze n x n zapisane wierszami. Element (i, j) ma indeks i * n + j.
void generate(std::span<double> a, unsigned seed);

// Norma Frobeniusa różnicy L * U - A.
double residual(std::span<const double> a,
                std::span<const double> l,
                std::span<const double> u,
                size_t n);
