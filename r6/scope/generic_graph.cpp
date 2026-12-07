// Feed preassembled risk-support graphs into the frozen R5 scalar SOC profiles.
#include "../../r5/conditional/conditional_soc.cpp"

extern "C" int solve_risk_graph(
    int horizon, double initial, double minimum, double maximum,
    double center, double terminal_cost, const int* offsets,
    const double* increments, const double* scores, const double* state_weights,
    int split_count, const int* splits, double* unrestricted, double* bounds,
    double* actions) {
    std::vector<Stage> stages;
    stages.reserve(horizon);
    for (int t = 0; t < horizon; ++t) {
        const int left = offsets[t];
        const int right = offsets[t + 1];
        const double* first = increments + left;
        const double* last = increments + right;
        const int zero = std::lower_bound(first, last, 0.) - increments;
        if (zero == right || increments[zero] != 0.) return 1;
        stages.push_back({lower_hull(first, scores + left, right - left, 1., 1.),
                          lower_hull(first, scores + left, zero - left + 1, 1., 1.),
                          lower_hull(increments + zero, scores + zero, right - zero, 1., 1.)});
    }
    const auto terminal = terminal_profile(minimum, maximum, center, terminal_cost);
    std::vector<Profile> prefix;
    prefix.reserve(horizon + 1);
    prefix.push_back({initial, initial, 0., {}});
    std::vector<Transition> trace(horizon);
    for (int t = 0; t < horizon; ++t) {
        prefix.push_back(transition(prefix.back(), stages[t].all, minimum, maximum,
                                    state_weights[t], &trace[t]));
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
    for (int j = 0; j < split_count; ++j) {
        const int t = splits[j];
        if (t < 0 || t >= horizon) return 2;
        for (int mode : {0, 1}) {
            const auto child = transition(prefix[t], for_sign(stages[t], mode), minimum,
                                          maximum, state_weights[t]);
            const int branch = 2 * j + mode;
            bounds[branch] = min_sum(child, suffix[t + 1]).first;
            if (recover(stages, prefix, trace, terminal, t, mode, minimum, maximum, 1.,
                        state_weights, actions + branch * horizon, bounds[branch]) != 0) return 3;
        }
    }
    return 0;
}
