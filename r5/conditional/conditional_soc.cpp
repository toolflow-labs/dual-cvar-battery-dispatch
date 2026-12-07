// Sign-conditioned bounds for the weighted, grouped battery energy chain.
#include "../../next_round/reviewer/method/soc_relaxation.cpp"
#include <functional>
#include <numeric>

namespace {
struct Profile {
    double left;
    double right;
    double value;
    std::vector<Segment> slopes;
};

struct Stage {
    std::vector<Knot> all;
    std::vector<Knot> discharge;
    std::vector<Knot> charge;
};

std::vector<Stage> grouped_stages(
    int horizon, int count, double eta, double dt, double plant_limit,
    double power_max, double width, const double* net, const double* mass,
    const double* energy, const double* peak, const double* export_scale,
    double import_scale, const double* charge_slope, const double* discharge_slope) {
    const int bins = static_cast<int>(std::ceil(2. * power_max / width));
    std::vector<Stage> stages;
    stages.reserve(horizon);
    std::vector<double> weight(bins), center(bins), powers, scores;
    powers.reserve(bins + 3);
    scores.reserve(bins + 3);
    for (int t = 0; t < horizon; ++t) {
        std::fill(weight.begin(), weight.end(), 0.);
        std::fill(center.begin(), center.end(), 0.);
        powers.clear();
        scores.clear();
        double value = -power_max * discharge_slope[t];
        double slope = discharge_slope[t];
        const auto add = [&](double kink, double coefficient) {
            if (coefficient == 0.) return;
            if (kink <= -power_max) {
                slope += coefficient;
            } else if (kink < power_max) {
                const int bucket = std::min(bins - 1, static_cast<int>((kink + power_max) / width));
                weight[bucket] += coefficient;
                center[bucket] += coefficient * kink;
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
        double prior = -power_max;
        const auto append = [&](double kink, double jump) {
            value += (kink - prior) * slope;
            powers.push_back(kink);
            scores.push_back(value);
            prior = kink;
            slope += jump;
        };
        append(prior, 0.);
        int zero = -1;
        for (int j = 0; j < bins; ++j) {
            if (weight[j] <= 0.) continue;
            const double kink = center[j] / weight[j];
            if (zero < 0 && kink >= 0.) {
                zero = static_cast<int>(powers.size());
                append(0., charge_slope[t] - discharge_slope[t]);
            }
            append(kink, weight[j]);
        }
        if (zero < 0) {
            zero = static_cast<int>(powers.size());
            append(0., charge_slope[t] - discharge_slope[t]);
        }
        append(power_max, 0.);
        const int size = static_cast<int>(powers.size());
        stages.push_back({lower_hull(powers.data(), scores.data(), size, eta, dt),
                          lower_hull(powers.data(), scores.data(), zero + 1, eta, dt),
                          lower_hull(powers.data() + zero, scores.data() + zero, size - zero, eta, dt)});
    }
    return stages;
}

Profile terminal_profile(double minimum, double maximum, double center, double terminal_cost) {
    std::vector<Segment> slopes;
    const double pivot = std::clamp(center, minimum, maximum);
    if (pivot > minimum) slopes.push_back({-terminal_cost, pivot - minimum, false});
    if (maximum > pivot) slopes.push_back({terminal_cost, maximum - pivot, false});
    return {minimum, maximum, terminal_cost * std::abs(minimum - center), std::move(slopes)};
}

void add_state_cost(Profile& profile, double weight) {
    profile.value += weight * profile.left;
    for (Segment& part : profile.slopes) part.slope += weight;
}

Profile transition(const Profile& previous, const std::vector<Knot>& hull,
                   double minimum, double maximum, double weight, Transition* trace = nullptr) {
    const double raw_left = previous.left + hull.front().x;
    const double left = std::max(minimum, raw_left);
    const double right = std::min(maximum, previous.right + hull.back().x);
    const auto merged = slope_union(previous.slopes, hull);
    double value = previous.value + hull.front().value;
    auto positive = restrict_soc(merged, raw_left, left, right, value);
    if (trace != nullptr) *trace = {raw_left, hull.front().x, merged};
    Profile result{left, right, value, std::move(positive)};
    add_state_cost(result, weight);
    return result;
}

struct Cursor {
    const Profile& profile;
    std::size_t index = 0;
    double end;
    double value;

    Cursor(const Profile& source, double start)
        : profile(source), end(source.left), value(source.value) {
        double position = source.left;
        for (const auto part : source.slopes) {
            end = position + part.length;
            value += (std::min(start, end) - position) * part.slope;
            if (start < end) return;
            position = end;
            ++index;
        }
        end = std::numeric_limits<double>::infinity();
    }

    double slope() const {
        return index < profile.slopes.size() ? profile.slopes[index].slope : 0.;
    }

    void move(double position) {
        if (position < end) return;
        ++index;
        end = index < profile.slopes.size() ? end + profile.slopes[index].length
                                           : std::numeric_limits<double>::infinity();
    }
};

std::pair<double, double> min_sum(const Profile& a, const Profile& b) {
    double position = std::max(a.left, b.left);
    const double right = std::min(a.right, b.right);
    if (position > right + 1e-8) return {std::numeric_limits<double>::infinity(), position};
    Cursor i(a, position), j(b, position);
    double value = i.value + j.value;
    while (position < right) {
        const double slope = i.slope() + j.slope();
        if (slope >= 0.) break;
        const double next = std::min({right, i.end, j.end});
        value += (next - position) * slope;
        position = next;
        i.move(position);
        j.move(position);
    }
    return {value, position};
}

int recover(const std::vector<Stage>& stages, const std::vector<Profile>& prefix,
            const std::vector<Transition>& prefix_trace, const Profile& terminal,
            int time, int mode, double minimum, double maximum, double dt,
            const double* state_weights, double* actions, double bound) {
    const int horizon = static_cast<int>(stages.size());
    std::vector<Transition> trace(horizon - time);
    Profile current = prefix[time];
    for (int t = time; t < horizon; ++t) {
        const auto& stage = stages[t];
        const auto& hull = t != time ? stage.all : mode == 0 ? stage.discharge : stage.charge;
        current = transition(current, hull, minimum, maximum, state_weights[t], &trace[t - time]);
    }
    const auto result = min_sum(current, terminal);
    if (std::abs(result.first - bound) > 1e-7 * (1. + std::abs(bound))) return 1;
    double selected = result.second;
    for (int t = horizon - 1; t >= 0; --t) {
        const auto& previous = t >= time ? trace[t - time] : prefix_trace[t];
        double remainder = selected - previous.left;
        double action = previous.minimum_action;
        for (const Segment& part : previous.slopes) {
            if (remainder <= 0.) break;
            const double allocated = std::min(remainder, part.length);
            if (part.new_stage) action += allocated;
            remainder -= allocated;
        }
        if (std::abs(remainder) > 5e-8) return 2;
        actions[t] = action / dt;
        selected -= action;
    }
    return std::abs(selected - prefix.front().left) <= 5e-8 ? 0 : 3;
}

const std::vector<Knot>& for_sign(const Stage& stage, int sign) {
    if (sign == 0) return stage.discharge;
    if (sign == 1) return stage.charge;
    return stage.all;
}

int recover_pattern(const std::vector<Stage>& stages, const Profile& terminal,
                    const std::vector<int>& pattern, double initial, double minimum,
                    double maximum, double dt, const double* state_weights,
                    double* actions, double bound) {
    const int horizon = static_cast<int>(stages.size());
    std::vector<Transition> trace(horizon);
    Profile current{initial, initial, 0., {}};
    for (int t = 0; t < horizon; ++t) {
        current = transition(current, for_sign(stages[t], pattern[t]), minimum, maximum,
                             state_weights[t], &trace[t]);
    }
    const auto result = min_sum(current, terminal);
    if (std::abs(result.first - bound) > 1e-7 * (1. + std::abs(bound))) return 1;
    double selected = result.second;
    for (int t = horizon - 1; t >= 0; --t) {
        double remainder = selected - trace[t].left;
        double action = trace[t].minimum_action;
        for (const Segment& part : trace[t].slopes) {
            if (remainder <= 0.) break;
            const double taken = std::min(remainder, part.length);
            if (part.new_stage) action += taken;
            remainder -= taken;
        }
        if (std::abs(remainder) > 5e-8) return 2;
        actions[t] = action / dt;
        selected -= action;
    }
    return std::abs(selected - initial) <= 5e-8 ? 0 : 3;
}

}  // namespace

// Both children include zero power. Grouped powers are convexified after
// restricting each child, so this condition cannot reuse a cross-zero hull.
extern "C" int conditional_soc_relaxation(
    int horizon, int count, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    double plant_limit, double power_max, double width,
    const double* net, const double* mass, const double* energy, const double* peak,
    const double* export_scale, double import_scale, const double* charge_slope,
    const double* discharge_slope, const double* state_weights,
    int split_count, const int* splits, double* unrestricted, double* bounds, double* actions) {
    if (width <= 0. || horizon <= 0 || split_count < 0 || initial < minimum - 1e-8
            || initial > maximum + 1e-8) return 1;
    const auto stages = grouped_stages(horizon, count, eta, dt, plant_limit, power_max, width,
                                      net, mass, energy, peak, export_scale, import_scale,
                                      charge_slope, discharge_slope);
    const auto terminal = terminal_profile(minimum, maximum, terminal_center, terminal_cost);
    std::vector<Profile> prefix;
    prefix.reserve(horizon + 1);
    prefix.push_back({initial, initial, 0., {}});
    std::vector<Transition> prefix_trace(horizon);
    for (int t = 0; t < horizon; ++t) {
        prefix.push_back(transition(prefix.back(), stages[t].all, minimum, maximum, state_weights[t],
                                    actions != nullptr ? &prefix_trace[t] : nullptr));
    }
    *unrestricted = min_sum(prefix.back(), terminal).first;

    std::vector<Profile> suffix(horizon + 1);
    suffix[horizon] = terminal;
    for (int t = horizon - 1; t >= 0; --t) {
        Profile future = suffix[t + 1];
        add_state_cost(future, state_weights[t]);
        std::vector<Knot> reflected;
        reflected.reserve(stages[t].all.size());
        for (auto i = stages[t].all.rbegin(); i != stages[t].all.rend(); ++i) {
            reflected.push_back({-i->x, i->value});
        }
        suffix[t] = transition(future, reflected, minimum, maximum, 0.);
    }
    for (int index = 0; index < split_count; ++index) {
        const int t = splits[index];
        if (t < 0 || t >= horizon) return 2;
        for (int mode : {0, 1}) {
            const auto& group = mode == 0 ? stages[t].discharge : stages[t].charge;
            const auto child = transition(prefix[t], group, minimum, maximum, state_weights[t]);
            const int branch = 2 * index + mode;
            bounds[branch] = min_sum(child, suffix[t + 1]).first;
            if (!std::isfinite(bounds[branch])) return 3;
            if (actions != nullptr && recover(stages, prefix, prefix_trace, terminal, t, mode,
                                              minimum, maximum, dt, state_weights,
                                              actions + branch * horizon, bounds[branch]) != 0) return 4;
        }
    }
    return 0;
}

// Joint conditioning on a bounded number of sign-restricted periods. Every
// original schedule belongs to at least one leaf. Partial-chain bounds prune
// only leaves that cannot improve the already evaluated surrogate leaves.
extern "C" int joint_soc_relaxation(
    int horizon, int count, double eta, double dt, double initial,
    double minimum, double maximum, double terminal_center, double terminal_cost,
    double plant_limit, double power_max, double width,
    const double* net, const double* mass, const double* energy, const double* peak,
    const double* export_scale, double import_scale, const double* charge_slope,
    const double* discharge_slope, const double* state_weights,
    int split_count, const int* splits, int split_limit, int capacity,
    double* unrestricted, double* bounds, double* joint, double* actions, int* counts) {
    if (width <= 0. || horizon <= 0 || split_count <= 0 || split_limit < 1 || capacity < 1
            || initial < minimum - 1e-8 || initial > maximum + 1e-8) return 1;
    const auto stages = grouped_stages(horizon, count, eta, dt, plant_limit, power_max, width,
                                      net, mass, energy, peak, export_scale, import_scale,
                                      charge_slope, discharge_slope);
    const auto terminal = terminal_profile(minimum, maximum, terminal_center, terminal_cost);
    std::vector<Profile> prefix;
    prefix.reserve(horizon + 1);
    prefix.push_back({initial, initial, 0., {}});
    for (int t = 0; t < horizon; ++t) {
        prefix.push_back(transition(prefix.back(), stages[t].all, minimum, maximum, state_weights[t]));
    }
    *unrestricted = min_sum(prefix.back(), terminal).first;
    std::vector<Profile> suffix(horizon + 1);
    suffix[horizon] = terminal;
    for (int t = horizon - 1; t >= 0; --t) {
        Profile future = suffix[t + 1];
        add_state_cost(future, state_weights[t]);
        std::vector<Knot> reflected;
        reflected.reserve(stages[t].all.size());
        for (auto i = stages[t].all.rbegin(); i != stages[t].all.rend(); ++i) {
            reflected.push_back({-i->x, i->value});
        }
        suffix[t] = transition(future, reflected, minimum, maximum, 0.);
    }
    std::vector<int> order(split_count);
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) {
        const int t = splits[i];
        if (t < 0 || t >= horizon) return 2;
        for (int mode : {0, 1}) {
            const auto child = transition(prefix[t], for_sign(stages[t], mode),
                                          minimum, maximum, state_weights[t]);
            bounds[2 * i + mode] = min_sum(child, suffix[t + 1]).first;
        }
    }
    const auto key = [&](int i) {
        return std::make_pair(std::min(bounds[2 * i], bounds[2 * i + 1]),
                              std::abs(bounds[2 * i] - bounds[2 * i + 1]));
    };
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return key(i) > key(j); });
    if (static_cast<int>(order.size()) > split_limit) order.resize(split_limit);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return splits[i] < splits[j]; });

    std::vector<int> pattern(horizon, -1);
    std::vector<std::pair<double, std::vector<int>>> leaders;
    int visited = 0;
    int pruned = 0;
    const std::function<void(int, const Profile&)> search = [&](int i, const Profile& state) {
        const int t = splits[order[i]];
        const bool leaf = i + 1 == static_cast<int>(order.size());
        const int preferred = bounds[2 * order[i] + 1] < bounds[2 * order[i]] ? 1 : 0;
        for (int mode : {preferred, 1 - preferred}) {
            pattern[t] = mode;
            Profile next = transition(state, for_sign(stages[t], mode), minimum, maximum, state_weights[t]);
            const double value = min_sum(next, suffix[t + 1]).first;
            if (static_cast<int>(leaders.size()) == capacity
                    && value > leaders.back().first + 1e-8 * (1. + std::abs(value))) {
                ++pruned;
                continue;
            }
            if (leaf) {
                ++visited;
                const auto position = std::upper_bound(leaders.begin(), leaders.end(), value,
                    [](double a, const std::pair<double, std::vector<int>>& b) { return a < b.first; });
                leaders.insert(position, {value, pattern});
                if (static_cast<int>(leaders.size()) > capacity) leaders.pop_back();
                continue;
            }
            const int end = splits[order[i + 1]];
            for (int j = t + 1; j < end; ++j) {
                next = transition(next, stages[j].all, minimum, maximum, state_weights[j]);
            }
            search(i + 1, next);
        }
        pattern[t] = -1;
    };
    search(0, prefix[splits[order.front()]]);
    if (leaders.empty()) return 3;
    *joint = leaders.front().first;
    for (std::size_t j = 0; j < leaders.size(); ++j) {
        if (actions != nullptr && recover_pattern(stages, terminal, leaders[j].second, initial,
                                                  minimum, maximum, dt, state_weights,
                                                  actions + j * horizon, leaders[j].first) != 0) return 4;
    }
    counts[0] = static_cast<int>(leaders.size());
    counts[1] = static_cast<int>(order.size());
    counts[2] = visited;
    counts[3] = pruned;
    return 0;
}
