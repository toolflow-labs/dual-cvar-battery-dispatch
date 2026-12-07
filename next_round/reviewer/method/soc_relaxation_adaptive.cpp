// Convex-hull stage minimization on an exact continuous battery energy chain.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
struct Knot {
    double x;
    double value;
};

struct Segment {
    double slope;
    double length;
    bool new_stage;
};

struct Transition {
    double left;
    double minimum_action;
    std::vector<Segment> slopes;
};

std::vector<Knot> lower_hull(const double* power, const double* value, int size,
                             double eta, double dt) {
    std::vector<Knot> hull;
    hull.reserve(size);
    for (int j = 0; j < size; ++j) {
        double change = dt * (power[j] < 0. ? power[j] / eta : power[j] * eta);
        const Knot point{change, value[j]};
        if (!hull.empty() && change == hull.back().x) {
            if (point.value >= hull.back().value) continue;
            hull.pop_back();
        }
        while (hull.size() >= 2) {
            const Knot a = hull[hull.size() - 2];
            const Knot b = hull.back();
            if ((b.value - a.value) * (point.x - b.x) <
                (point.value - b.value) * (b.x - a.x)) break;
            hull.pop_back();
        }
        hull.push_back(point);
    }
    return hull;
}

std::vector<Segment> slope_union(const std::vector<Segment>& old,
                                 const std::vector<Knot>& current) {
    std::vector<Segment> merged;
    merged.reserve(old.size() + current.size() - 1);
    std::size_t i = 0;
    std::size_t j = 1;
    while (i < old.size() || j < current.size()) {
        const double x = j < current.size() ? current[j].x - current[j - 1].x : 0.;
        const double slope = x > 0. ? (current[j].value - current[j - 1].value) / x
                                     : std::numeric_limits<double>::infinity();
        if (i < old.size() && old[i].slope <= slope) {
            merged.push_back({old[i].slope, old[i].length, false});
            ++i;
        } else {
            merged.push_back({slope, x, true});
            ++j;
        }
    }
    return merged;
}

std::vector<Segment> restrict_soc(const std::vector<Segment>& slopes, double raw_left,
                                   double admissible_left, double admissible_right,
                                   double& value) {
    std::vector<Segment> kept;
    kept.reserve(slopes.size());
    double position = raw_left;
    for (const Segment segment : slopes) {
        const double end = position + segment.length;
        const double consumed = std::max(0., std::min(end, admissible_left) - position);
        value += consumed * segment.slope;
        const double retained = std::min(end, admissible_right) - std::max(position, admissible_left);
        if (retained > 1e-14) {
            kept.push_back({segment.slope, retained, false});
        }
        if (end >= admissible_right) break;
        position = end;
    }
    return kept;
}

}  // namespace

extern "C" int soc_relaxation(
    int horizon, int span, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    const double* powers, const double* scores, const double* state_weights,
    double* optimum, double* actions) {
    if (horizon <= 0 || span < 2 || initial < minimum - 1e-8 || initial > maximum + 1e-8) {
        return 1;
    }
    double left = initial;
    double right = initial;
    double value = 0.;
    std::vector<Segment> slopes;
    std::vector<Transition> trace;
    trace.reserve(horizon);
    for (int step = 0; step < horizon; ++step) {
        const auto hull = lower_hull(powers + step * span, scores + step * span, span, eta, dt);
        if (hull.size() < 2 || hull.front().x > 0. || hull.back().x < 0.) return 2;
        const double u = left + hull.front().x;
        const double v = right + hull.back().x;
        const auto merged = slope_union(slopes, hull);
        left = std::max(minimum, u);
        right = std::min(maximum, v);
        if (left > right) return 3;
        value += hull.front().value;
        slopes = restrict_soc(merged, u, left, right, value);
        value += state_weights[step] * left;
        for (Segment& s : slopes) s.slope += state_weights[step];
        trace.push_back({u, hull.front().x, merged});
    }

    double selected = left;
    double best = value + terminal_cost * std::abs(left - terminal_center);
    double x = left;
    for (const Segment& segment : slopes) {
        const double end = x + segment.length;
        if (x < terminal_center && terminal_center < end) {
            const double candidate = value + segment.slope * (terminal_center - x);
            if (candidate < best) {
                best = candidate;
                selected = terminal_center;
            }
        }
        value += segment.length * segment.slope;
        const double candidate = value + terminal_cost * std::abs(end - terminal_center);
        if (candidate < best) {
            best = candidate;
            selected = end;
        }
        x = end;
    }

    for (int step = horizon - 1; step >= 0; --step) {
        const Transition& transition = trace[step];
        double remainder = selected - transition.left;
        double action = transition.minimum_action;
        for (const Segment& s : transition.slopes) {
            if (remainder <= 0.) break;
            const double allocated = std::min(remainder, s.length);
            if (s.new_stage) action += allocated;
            remainder -= allocated;
        }
        if (std::abs(remainder) > 5e-8) return 4;
        actions[step] = action / dt;
        selected -= action;
    }
    if (std::abs(selected - initial) > 5e-8 || !std::isfinite(best)) return 5;
    *optimum = best;
    return 0;
}

// Convert reverse hinges to an affine term plus a conventional increasing
// hinge, then merge nearby weighted kinks by Jensen's inequality.
namespace {
int weighted_soc_relaxation(
    int horizon, int count, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    double plant_limit, double power_max, double width, double stage_error,
    const double* net, const double* mass, const double* energy, const double* peak,
    const double* export_scale, double import_scale, const double* charge_slope,
    const double* discharge_slope, const double* state_weights,
    double* optimum, double* actions) {
    if (width <= 0.) return 6;
    const int bins = static_cast<int>(std::ceil(2. * power_max / width));
    const bool adaptive = std::isfinite(stage_error);
    std::vector<std::vector<Knot>> profiles(horizon);
    std::size_t capacity = 0;
    std::vector<std::vector<Knot>> raw(adaptive ? bins : 0);
    std::vector<double> weight(bins);
    std::vector<double> center(bins);
    for (int t = 0; t < horizon; ++t) {
        std::fill(weight.begin(), weight.end(), 0.);
        std::fill(center.begin(), center.end(), 0.);
        if (adaptive) {
            for (auto& group : raw) group.clear();
        }
        double value = -power_max * discharge_slope[t];
        double slope = discharge_slope[t];
        const auto add = [&](double kink, double coefficient) {
            if (coefficient == 0.) return;
            if (kink <= -power_max) {
                slope += coefficient;
            } else if (kink < power_max) {
                const int bucket = std::min(bins-1, static_cast<int>((kink+power_max) / width));
                weight[bucket] += coefficient;
                center[bucket] += coefficient * kink;
                if (adaptive) raw[bucket].push_back({kink, coefficient});
            }
        };
        for (int i = 0; i < count; ++i) {
            const std::size_t offset = static_cast<std::size_t>(i) * horizon + t;
            const double kink = -net[offset];
            const double imported = kink + plant_limit;
            const double exported_weight = export_scale[t] * mass[i] + dt * energy[i] + peak[offset];
            const double imported_weight = import_scale * mass[i] + dt * energy[i];
            value += exported_weight * std::max(0., kink + power_max);
            value += imported_weight * std::max(0., -power_max - imported);
            slope -= exported_weight;
            add(kink, exported_weight);
            add(imported, imported_weight);
        }
        auto& profile = profiles[t];
        double prior = -power_max;
        const auto append = [&](double kink, double jump) {
            value += (kink-prior) * slope;
            profile.push_back({kink, value});
            prior = kink;
            slope += jump;
        };
        append(prior,0.);
        bool included_zero = false;
        const auto append_hinge = [&](double kink, double coefficient) {
            if (!included_zero && kink >= 0.) {
                append(0., charge_slope[t]-discharge_slope[t]);
                included_zero = true;
            }
            append(kink,coefficient);
        };
        for (int j = 0; j < bins; ++j) {
            if (weight[j] <= 0.) continue;
            if (!adaptive || weight[j] * width / 4. <= stage_error || raw[j].size() < 2) {
                append_hinge(center[j] / weight[j], weight[j]);
                continue;
            }
            auto& points = raw[j];
            std::sort(points.begin(), points.end(), [](const Knot& a, const Knot& b){
                return a.x < b.x;
            });
            std::size_t index = 0;
            while (index < points.size()) {
                const double low = points[index].x;
                double total = points[index].value;
                double moment = total * low;
                ++index;
                while (index < points.size()) {
                    const double next_total = total + points[index].value;
                    if (next_total * (points[index].x - low) / 4. > stage_error) break;
                    total = next_total;
                    moment += points[index].value * points[index].x;
                    ++index;
                }
                append_hinge(moment / total, total);
            }
        }
        if (!included_zero) append(0.,charge_slope[t]-discharge_slope[t]);
        append(power_max,0.);
        capacity = std::max(capacity, profile.size());
    }
    std::vector<double> unique_power(static_cast<std::size_t>(horizon)*capacity,power_max);
    std::vector<double> unique_value(static_cast<std::size_t>(horizon)*capacity);
    for (int t = 0; t < horizon; ++t) {
        const auto& profile = profiles[t];
        const std::size_t start = static_cast<std::size_t>(t)*capacity;
        for (std::size_t j=0; j<capacity; ++j) {
            const Knot point = j<profile.size() ? profile[j] : profile.back();
            unique_power[start+j] = point.x;
            unique_value[start+j] = point.value;
        }
    }
    return soc_relaxation(horizon, static_cast<int>(capacity), eta, dt, initial, minimum, maximum,
                          terminal_center, terminal_cost, unique_power.data(), unique_value.data(),
                          state_weights, optimum, actions);
}
}  // namespace

extern "C" int grouped_soc_relaxation(
    int horizon, int count, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    double plant_limit, double power_max, double width,
    const double* net, const double* mass, const double* energy, const double* peak,
    const double* export_scale, double import_scale, const double* charge_slope,
    const double* discharge_slope, const double* state_weights,
    double* optimum, double* actions) {
    return weighted_soc_relaxation(horizon, count, eta, dt, initial, minimum, maximum,
                                   terminal_center, terminal_cost, plant_limit, power_max, width,
                                   std::numeric_limits<double>::infinity(), net, mass, energy, peak,
                                   export_scale, import_scale, charge_slope, discharge_slope,
                                   state_weights, optimum, actions);
}

extern "C" int adaptive_soc_relaxation(
    int horizon, int count, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    double plant_limit, double power_max, double width, double stage_error,
    const double* net, const double* mass, const double* energy, const double* peak,
    const double* export_scale, double import_scale, const double* charge_slope,
    const double* discharge_slope, const double* state_weights,
    double* optimum, double* actions) {
    return weighted_soc_relaxation(horizon, count, eta, dt, initial, minimum, maximum,
                                   terminal_center, terminal_cost, plant_limit, power_max, width,
                                   stage_error, net, mass, energy, peak,
                                   export_scale, import_scale, charge_slope, discharge_slope,
                                   state_weights, optimum, actions);
}
