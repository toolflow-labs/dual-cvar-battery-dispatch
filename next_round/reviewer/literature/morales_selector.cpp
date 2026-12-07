#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace {
using Mask = std::uint64_t;
constexpr double tol = 1e-7;
struct Cut { Mask member; Mask continuous; };
struct Trial {
    int split = -2;
    bool split_right = false;
    Mask removable = 0;
    double score = 0.;
};

Mask bit(int t) { return Mask{1} << t; }
bool contains(Mask mask, int t) { return (mask & bit(t)) != 0; }
int count(Mask mask) { return __builtin_popcountll(mask); }

struct Selector {
    int horizon;
    Mask eligible, cycling = 0;
    double initial, capacity, uc, ud;
    const double *c, *d, *z, *soc, *c_bound, *d_bound;
    std::map<Mask, Trial> memo;
    std::set<std::pair<Mask, Mask>> submitted;
    std::vector<Cut> cuts;

    Selector(int h, Mask e, double s, double upper, double cc, double dd,
             const double *cp, const double *dp, const double *zp, const double *socp,
             const double *bc, const double *bd)
        : horizon(h), eligible(e), initial(s), capacity(upper), uc(cc), ud(dd),
          c(cp), d(dp), z(zp), soc(socp), c_bound(bc), d_bound(bd) {
        for (int t = 0; t < horizon; ++t)
            if (contains(eligible, t) && c[t] > tol && d[t] > tol) cycling |= bit(t);
    }

    bool relevant(Mask mask) const { return (mask & cycling) && count(mask) >= 2; }

    void add(Mask mask, Mask inside, double value) {
        if (value > tol && submitted.emplace(mask, inside).second)
            cuts.push_back({mask, inside});
    }

    const Trial& evaluate(Mask mask) {
        const auto found = memo.find(mask);
        if (found != memo.end()) return found->second;
        Trial result;
        const int first = __builtin_ctzll(mask);
        const int last = 63 - __builtin_clzll(mask);
        double before_first = std::max(0., initial - first * ud);
        double total = 0., state = before_first, remaining = 0.;
        std::array<double, 63> after{}, gain{};
        for (int t = first; t <= last; ++t) {
            bool inside = contains(mask, t);
            double next = inside ? std::min(capacity, state + uc) : std::max(0., state - ud);
            if (inside) { total += next - state; remaining += c_bound[t]; }
            after[t] = next;
            state = next;
        }
        if (capacity - before_first >= remaining - tol) {
            result.split = first - 1;
        } else {
            for (int t = first; t < last; ++t) {
                if (contains(mask, t)) {
                    remaining -= c_bound[t];
                } else if (capacity - after[t] >= remaining - tol || after[t] <= tol) {
                    result.split = t;
                    result.split_right = capacity - after[t] < remaining - tol;
                    break;
                }
            }
        }
        double kappa = capacity;
        for (int t = last; t >= first; --t) {
            const double previous = t == first ? before_first : after[t - 1];
            if (contains(mask, t)) {
                const double phi_minus = std::max(0., previous - ud);
                gain[t] = std::max(0., after[t] - kappa) - std::max(0., phi_minus - kappa)
                          - (after[t] - previous);
                kappa = std::max(0., kappa - uc);
            } else {
                kappa = std::min(capacity, kappa + ud);
            }
        }
        double actual = -total, robust_actual = -total;
        Mask actual_selection = 0, robust_selection = 0;
        result.score = -total;
        for (int t = first; t <= last; ++t) {
            if (!contains(mask, t)) continue;
            const double g = gain[t], credit = g * (1. - z[t]);
            double cpart = c_bound[t] > tol ? std::clamp(c[t] / c_bound[t], 0., 1.) : 0.;
            double dpart = d_bound[t] > tol ? std::clamp(d[t] / d_bound[t], 0., 1.) : 0.;
            const double worst = g > 0. ? g * (1. - cpart) : g * dpart;
            actual += c[t] - std::min(d[t], credit);
            result.score += c[t] - std::min(d[t], worst);
            if (d[t] <= credit) actual_selection |= bit(t);
            if (d[t] <= worst) robust_selection |= bit(t);
            robust_actual += c[t] - (d[t] <= worst ? d[t] : credit);
            if (c[t] <= tol && (g <= tol || (z[t] <= tol && d[t] >= g - tol)))
                result.removable |= bit(t);
        }
        if (result.split == -2) {
            add(mask, actual_selection, actual);
            add(mask, robust_selection, robust_actual);
        }
        return memo.emplace(mask, result).first->second;
    }

    void settle(Mask initial_mask, std::set<Mask>& states) {
        std::vector<Mask> pool{initial_mask};
        while (!pool.empty()) {
            Mask mask = pool.back();
            pool.pop_back();
            if (!relevant(mask)) continue;
            const auto &candidate = evaluate(mask);
            if (candidate.split >= -1) {
                Mask left = bit(candidate.split + 1) - 1;
                pool.push_back(mask & left);
                if (candidate.split_right) pool.push_back(mask & ~left);
            } else if (candidate.removable && count(mask & ~candidate.removable) >= 2) {
                pool.push_back(mask & ~candidate.removable);
            } else {
                states.insert(mask);
            }
        }
    }

    Mask interval(int start, int stop) const {
        return (bit(stop + 1) - bit(start)) & eligible;
    }

    void run() {
        if (!cycling) return;
        std::array<int, 63> starts{}, stops{};
        for (int t = 0; t < horizon; ++t) {
            if (!contains(cycling, t)) continue;
            int start = 0, stop = horizon - 1;
            for (int k = t - 1; k >= 0; --k)
                if (soc[k] <= tol) { start = k + 1; break; }
            for (int k = t; k < horizon; ++k)
                if (soc[k] >= capacity - tol) { stop = k; break; }
            starts[t] = start;
            stops[t] = stop;
        }

        std::vector<Mask> scan;
        for (int l = 0; l < horizon; ++l) {
            if (!contains(eligible, l)) continue;
            for (int r = l + 1; r < horizon; ++r) {
                if (!contains(eligible, r)) continue;
                Mask mask = interval(l, r);
                if (!relevant(mask)) continue;
                bool in_envelope = false;
                for (int t = l; t <= r; ++t)
                    if (contains(cycling, t) && l >= starts[t] && r <= stops[t]) {
                        in_envelope = true;
                        break;
                    }
                if (in_envelope) scan.push_back(mask);
            }
        }
        if (scan.empty()) {
            for (int l = 0; l < horizon; ++l) {
                if (!contains(eligible, l)) continue;
                for (int r = l + 1; r < horizon; ++r) {
                    Mask mask = interval(l, r);
                    if (contains(eligible, r) && relevant(mask)) scan.push_back(mask);
                }
            }
        }
        for (auto mask : scan) evaluate(mask);
        std::set<Mask> settled_starts;
        for (auto mask : scan) settle(mask & ~evaluate(mask).removable, settled_starts);
        if (!cuts.empty()) return;

        std::vector<Mask> ranked(settled_starts.begin(), settled_starts.end());
        std::stable_sort(ranked.begin(), ranked.end(), [this](Mask a, Mask b) {
            return evaluate(a).score > evaluate(b).score;
        });
        std::set<Mask> unique;
        for (int t = 0; t < horizon; ++t) {
            if (!contains(cycling, t)) continue;
            settle(interval(starts[t], stops[t]), unique);
            int chosen = 0;
            for (auto mask : ranked) {
                if (contains(mask, t)) {
                    unique.insert(mask);
                    if (++chosen == 2) break;
                }
            }
        }
        std::vector<Mask> seed(unique.begin(), unique.end());
        std::stable_sort(seed.begin(), seed.end(), [](Mask a, Mask b) { return count(a) < count(b); });
        std::set<Mask> visited;
        for (auto mask : seed) {
            while (mask && visited.insert(mask).second) {
                Mask chosen = 0;
                double score = -INFINITY;
                for (int t = 0; t < horizon; ++t) {
                    if (!contains(mask, t)) continue;
                    Mask subset = mask & ~bit(t);
                    if (!relevant(subset)) continue;
                    const Trial &candidate = evaluate(subset);
                    double value = candidate.split == -2 ? candidate.score : -INFINITY;
                    if (chosen == 0 || value > score) {
                        chosen = subset;
                        score = value;
                    }
                }
                if (!chosen) break;
                std::set<Mask> options;
                settle(chosen, options);
                mask = 0;
                score = -INFINITY;
                for (auto option : options) {
                    const auto &candidate = evaluate(option);
                    if (mask == 0 || candidate.score > score) {
                        mask = option;
                        score = candidate.score;
                    }
                }
            }
        }
    }
};
}

extern "C" int morales_separate(
    int h, Mask eligible, double initial, double capacity, double uc, double ud,
    const double *c, const double *d, const double *z, const double *soc,
    const double *cb, const double *db, int cap, Mask *out
) {
    if (h < 2) return 0;
    if (h > 62) return -1;
    Selector model(h, eligible, initial, capacity, uc, ud, c, d, z, soc, cb, db);
    model.run();
    int n = static_cast<int>(model.cuts.size());
    if (n > cap) return -n;
    for (int i = 0; i < n; ++i) {
        out[2 * i] = model.cuts[i].member;
        out[2 * i + 1] = model.cuts[i].continuous;
    }
    return n;
}
