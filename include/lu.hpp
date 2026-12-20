#pragma once

#include <stddef.h>
#include <span>

// A, L i U to rozłączne macierze n x n zapisane wierszami.
using Solver = int (*)(std::span<const double>, std::span<double>,
                       std::span<double>, size_t, size_t);

// 0 = sukces, 1 = zerowy dzielnik, 2 = niepoprawne argumenty.
int sequential(std::span<const double> a, std::span<double> l,
               std::span<double> u, size_t n, size_t p = 1);

void clear_lu(std::span<double> l, std::span<double> u, size_t n);
int pivot(std::span<const double> a, std::span<double> l,
          std::span<double> u, size_t n, size_t k);
void pairs(std::span<const double> a, std::span<double> l,
           std::span<double> u, size_t n, size_t k, size_t rank, size_t p);
