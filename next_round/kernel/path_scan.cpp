#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void dispatch_scan(
    int paths, int horizon, int lead, const double* net,
    const double* stage, const std::uint8_t* mode, double limit, double power,
    double dt, double efficiency, double export_price,
    double* costs, double* losses, std::int64_t* peak_time,
    std::uint8_t* direct_active, std::uint8_t* perspective_active,
    std::uint8_t* excess_active
) {
    const bool physical = costs != nullptr;
    const bool relaxed = losses != nullptr;
    for (int s = 0; s < paths; ++s) {
        double trade = 0.0;
        double physical_energy = 0.0;
        double physical_peak = 0.0;
        double relaxed_energy = 0.0;
        double relaxed_peak = 0.0;
        int winning_stage = 0;
        for (int t = 0; t < horizon; ++t) {
            const int index = s * horizon + t;
            const double load = net[index];
            const double* point = stage + 6 * t;
            if (physical) {
                const double grid = load + point[4];
                const double sold = std::max(-grid, 0.0);
                trade += std::max(grid, 0.0) * point[5] - sold * export_price;
                physical_energy += sold + std::max(grid - limit, 0.0);
                if (t < lead) {
                    physical_peak = std::max(physical_peak, sold);
                }
            }
            if (relaxed) {
                const double direct = -load - (mode[t] ? point[1] : efficiency * point[0]);
                const double floor = std::max(0.0, direct);
                const double perspective = point[2] + load * (point[3] - 1.0);
                const bool higher = mode[t] && load < power && perspective > floor;
                const double reverse = higher ? perspective : floor;
                const double excess = load + point[1] - limit;
                direct_active[index] = direct > 0.0 && !higher;
                perspective_active[index] = higher;
                excess_active[index] = excess > 0.0;
                relaxed_energy += reverse + std::max(excess, 0.0);
                if (t < lead && reverse > relaxed_peak) {
                    relaxed_peak = reverse;
                    winning_stage = t;
                }
            }
        }
        if (physical) {
            costs[s] = dt * trade;
            costs[paths + s] = dt * physical_energy;
            costs[2 * paths + s] = physical_peak;
        }
        if (relaxed) {
            losses[s] = dt * relaxed_energy;
            losses[paths + s] = relaxed_peak;
            peak_time[s] = winning_stage;
        }
    }
}
