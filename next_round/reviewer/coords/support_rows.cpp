#include <cmath>
#include <cstdint>

// Transform signed-rate rows a*r+b*p to
// (eta*a+b)*c+(-a/eta-b)*d. The unchanged columns keep their current indices.
extern "C" int transform_supports(
    int row_count, int nnz, int core_columns, double eta, double power,
    const std::int32_t* starts, const std::int32_t* indexes, const double* values,
    std::int32_t* out_starts, std::int32_t* out_indexes, double* out_values,
    double* safety_slack
) {
    int output = 0;
    for (int row = 0; row < row_count; ++row) {
        out_starts[row] = output;
        safety_slack[row] = 0.0;
        int entry = starts[row];
        const int end = row + 1 < row_count ? starts[row + 1] : nnz;
        while (entry < end) {
            const int index = indexes[entry];
            if (index >= core_columns || index % 5 > 1) {
                out_indexes[output] = index;
                out_values[output++] = values[entry++];
                continue;
            }
            const int slot = index - index % 5;
            double rate = 0.0;
            double grid = 0.0;
            if (index == slot) rate = values[entry++];
            if (entry < end && indexes[entry] == slot + 1) grid = values[entry++];
            double charge = eta * rate + grid;
            double discharge = -rate / eta - grid;
            if (std::abs(charge) > 1e-9) {
                out_indexes[output] = slot;
                out_values[output++] = charge;
            } else {
                safety_slack[row] += std::abs(charge) * power;
            }
            if (std::abs(discharge) > 1e-9) {
                out_indexes[output] = slot + 1;
                out_values[output++] = discharge;
            } else {
                safety_slack[row] += std::abs(discharge) * power;
            }
        }
    }
    out_starts[row_count] = output;
    return output;
}
