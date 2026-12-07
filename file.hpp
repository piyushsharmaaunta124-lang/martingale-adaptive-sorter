#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

struct SortTelemetry {
    uint64_t comparisons = 0;
    double descent_density = 0.0;
    double variance_proxy = 0.0; // Sum of c_t^2 for Freedman/Azuma bounds
    std::string strategy_used;
};

template <bool EnableTelemetry = true>
class AdaptiveMartingaleSorter {
private:
    std::mt19937_64 rng;
    SortTelemetry stats;

    // Lemire's fast bounded random integer in [0, range) without modulo division
    inline uint32_t fast_rand(uint32_t range) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(rng())) * range) >> 32;
    }

    template <typename T>
    inline bool less_than(const T& a, const T& b) {
        if constexpr (EnableTelemetry) {
            stats.comparisons++;
        }
        return a < b;
    }

    template <typename T>
    double compute_descent_density(const std::vector<T>& arr) {
        if (arr.size() < 2) return 0.0;
        uint64_t descents = 0;
        const size_t n = arr.size();
        for (size_t i = 0; i + 1 < n; ++i) {
            // Branchless increment friendly
            descents += less_than(arr[i + 1], arr[i]);
        }
        return static_cast<double>(descents) / (n - 1);
    }

    template <typename T>
    void insertion_sort(std::vector<T>& arr, int left, int right) {
        for (int i = left + 1; i <= right; ++i) {
            T key = std::move(arr[i]);
            int j = i - 1;
            while (j >= left && less_than(key, arr[j])) {
                arr[j + 1] = std::move(arr[j]);
                --j;
            }
            arr[j + 1] = std::move(key);
        }
    }

    template <typename T>
    int hoare_partition(std::vector<T>& arr, int left, int right, bool use_median_of_three) {
        uint32_t n = static_cast<uint32_t>(right - left + 1);
        if constexpr (EnableTelemetry) {
            stats.variance_proxy += static_cast<double>(n) * n;
        }

        int pivot_idx = left + static_cast<int>(fast_rand(n));
        if (use_median_of_three && n >= 3) {
            int a = left + static_cast<int>(fast_rand(n));
            int b = left + static_cast<int>(fast_rand(n));
            int c = left + static_cast<int>(fast_rand(n));
            if (less_than(arr[a], arr[b])) {
                pivot_idx = less_than(arr[b], arr[c]) ? b : (less_than(arr[a], arr[c]) ? c : a);
            } else {
                pivot_idx = less_than(arr[a], arr[c]) ? a : (less_than(arr[b], arr[c]) ? c : b);
            }
        }

        // Move chosen pivot to middle and extract value
        std::swap(arr[pivot_idx], arr[left + (right - left) / 2]);
        T pivot = arr[left + (right - left) / 2];

        int i = left - 1;
        int j = right + 1;
        while (true) {
            do { ++i; } while (less_than(arr[i], pivot));
            do { --j; } while (less_than(pivot, arr[j]));
            if (i >= j) return j;
            std::swap(arr[i], arr[j]);
        }
    }

    template <typename T>
    void quicksort(std::vector<T>& arr, int left, int right, bool weighted) {
        while (right - left + 1 > 24) {
            int p = hoare_partition(arr, left, right, weighted);
            // Tail-call optimization: recurse on smaller half first to cap stack at O(log n)
            if (p - left < right - p) {
                quicksort(arr, left, p, weighted);
                left = p + 1;
            } else {
                quicksort(arr, p + 1, right, weighted);
                right = p;
            }
        }
        if (left < right) {
            insertion_sort(arr, left, right);
        }
    }

public:
    explicit AdaptiveMartingaleSorter(uint64_t seed = 42) : rng(seed) {}

    template <typename T>
    SortTelemetry sort(std::vector<T>& arr) {
        if constexpr (EnableTelemetry) {
            stats = SortTelemetry{};
        }
        if (arr.size() < 2) return stats;

        double density = compute_descent_density(arr);
        if constexpr (EnableTelemetry) {
            stats.descent_density = density;
        }

        if (density < 0.05) {
            if constexpr (EnableTelemetry) stats.strategy_used = "Deterministic_Insertion";
            insertion_sort(arr, 0, static_cast<int>(arr.size()) - 1);
        } else if (density > 0.95) {
            if constexpr (EnableTelemetry) stats.strategy_used = "Reverse_Then_Insertion";
            std::reverse(arr.begin(), arr.end());
            insertion_sort(arr, 0, static_cast<int>(arr.size()) - 1);
        } else {
            bool eulerian_skew = std::abs(density - 0.5) > 0.15;
            if constexpr (EnableTelemetry) {
                stats.strategy_used = eulerian_skew ? "Eulerian_Weighted_QSort" : "Standard_Rand_QSort";
            }
            quicksort(arr, 0, static_cast<int>(arr.size()) - 1, eulerian_skew);
        }
        return stats;
    }
};