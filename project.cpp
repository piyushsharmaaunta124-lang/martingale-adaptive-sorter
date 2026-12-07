
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>

struct SortTelemetry {
    uint64_t comparisons = 0;
    double descent_density = 0.0;
    double variance_proxy = 0.0; // Sum of c_t^2 for Freedman/Azuma bounds
    std::string strategy_used;
};

class AdaptiveMartingaleSorter {
private:
    std::mt19937_64 rng;
    SortTelemetry stats;

    template <typename T>
    bool less_than(const T& a, const T& b) {
        stats.comparisons++;
        return a < b;
    }

    template <typename T>
    double compute_descent_density(const std::vector<T>& arr) {
        if (arr.size() < 2) return 0.0;
        uint64_t descents = 0;
        for (size_t i = 0; i + 1 < arr.size(); ++i) {
            if (less_than(arr[i + 1], arr[i])) {
                descents++;
            }
        }
        return static_cast<double>(descents) / (arr.size() - 1);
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
    int partition(std::vector<T>& arr, int left, int right, bool use_median_of_three) {
        int n = right - left + 1;
        // Record bounded martingale difference c_t <= n
        stats.variance_proxy += static_cast<double>(n) * n;

        int pivot_idx = left + (rng() % n);
        if (use_median_of_three && n >= 3) {
            int a = left + (rng() % n);
            int b = left + (rng() % n);
            int c = left + (rng() % n);
            // Median of three random elements weighted by descent skew
            if (less_than(arr[a], arr[b])) {
                pivot_idx = less_than(arr[b], arr[c]) ? b : (less_than(arr[a], arr[c]) ? c : a);
            } else {
                pivot_idx = less_than(arr[a], arr[c]) ? a : (less_than(arr[b], arr[c]) ? c : b);
            }
        }

        std::swap(arr[pivot_idx], arr[right]);
        const T& pivot = arr[right];
        int i = left - 1;

        for (int j = left; j < right; ++j) {
            if (less_than(arr[j], pivot)) {
                ++i;
                std::swap(arr[i], arr[j]);
            }
        }
        std::swap(arr[i + 1], arr[right]);
        return i + 1;
    }

    template <typename T>
    void quicksort(std::vector<T>& arr, int left, int right, bool weighted) {
        if (left >= right) return;
        if (right - left + 1 <= 16) {
            insertion_sort(arr, left, right);
            return;
        }
        int p = partition(arr, left, right, weighted);
        quicksort(arr, left, p - 1, weighted);
        quicksort(arr, p + 1, right, weighted);
    }

public:
    explicit AdaptiveMartingaleSorter(uint64_t seed = 42) : rng(seed) {}

    template <typename T>
    SortTelemetry sort(std::vector<T>& arr) {
        stats = SortTelemetry{};
        if (arr.size() < 2) return stats;

        stats.descent_density = compute_descent_density(arr);

        // Threshold routing based on Eulerian deviation from 0.5
        if (stats.descent_density < 0.05) {
            stats.strategy_used = "Deterministic_Insertion";
            insertion_sort(arr, 0, static_cast<int>(arr.size()) - 1);
        } else if (stats.descent_density > 0.95) {
            stats.strategy_used = "Reverse_Then_Insertion";
            std::reverse(arr.begin(), arr.end());
            insertion_sort(arr, 0, static_cast<int>(arr.size()) - 1);
        } else {
            // Weight pivot sampling if descent density deviates significantly from 0.5
            bool eulerian_skew = std::abs(stats.descent_density - 0.5) > 0.15;
            stats.strategy_used = eulerian_skew ? "Eulerian_Weighted_QSort" : "Standard_Rand_QSort";
            quicksort(arr, 0, static_cast<int>(arr.size()) - 1, eulerian_skew);
        }
        return stats;
    }
};