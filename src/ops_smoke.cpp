// ops.cpp 的数值 sanity check：每个算子用独立的朴素标量参考实现对比。
// 构建：cmake --build build --target ops_smoke && ./build/ops_smoke
#include "ops.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const std::string& name, bool ok, double max_abs, double rel, double tol) {
    std::printf("[%s] %-34s max_abs=%.3e rel=%.3e tol=%.1e\n", ok ? "PASS" : "FAIL",
                name.c_str(), max_abs, rel, tol);
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
}

void check(const std::string& name, const torch::Tensor& got, const torch::Tensor& want,
           double tol = 1e-5) {
    if (got.sizes() != want.sizes()) {
        std::printf("[FAIL] %-34s shape mismatch\n", name.c_str());
        ++g_fail;
        return;
    }
    auto g = got.to(torch::kFloat64).contiguous();
    auto w = want.to(torch::kFloat64).contiguous();
    auto diff = (g - w).abs();
    const double max_abs = diff.numel() ? diff.max().item<double>() : 0.0;
    const double scale = w.numel() ? w.abs().max().item<double>() : 0.0;
    const double rel = max_abs / (scale + 1e-12);
    report(name, max_abs <= tol || rel <= tol, max_abs, rel, tol);
}

void check_int(const std::string& name, const torch::Tensor& got, const torch::Tensor& want) {
    if (got.sizes() != want.sizes()) {
        std::printf("[FAIL] %-34s shape mismatch\n", name.c_str());
        ++g_fail;
        return;
    }
    auto g = got.to(torch::kLong).contiguous();
    auto w = want.to(torch::kLong).contiguous();
    const bool ok = g.equal(w);
    report(name, ok, ok ? 0.0 : 1.0, ok ? 0.0 : 1.0, 0.0);
}

// ---------------------------------------------------------------------------
// 朴素参考实现（标量循环，fp64）
// ---------------------------------------------------------------------------
torch::Tensor ref_rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
    auto xd = x.to(torch::kFloat64).contiguous();
    auto wd = weight.to(torch::kFloat64).contiguous();
    const int64_t D = xd.size(-1);
    const int64_t N = xd.numel() / D;
    auto out = torch::empty_like(xd);
    const double* xp = xd.data_ptr<double>();
    const double* wp = wd.data_ptr<double>();
    double* op = out.data_ptr<double>();
    for (int64_t n = 0; n < N; ++n) {
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) ss += xp[n * D + d] * xp[n * D + d];
        const double rms = std::sqrt(ss / static_cast<double>(D) + eps);
        for (int64_t d = 0; d < D; ++d) op[n * D + d] = xp[n * D + d] / rms * wp[d];
    }
    return out;
}

torch::Tensor ref_rms_norm_grouped(const torch::Tensor& x, const torch::Tensor& weight,
                                   int64_t group_size, double eps) {
    auto xd = x.to(torch::kFloat64).contiguous();
    auto wd = weight.to(torch::kFloat64).contiguous();
    const int64_t D = xd.size(-1);
    const int64_t G = D / group_size;
    const int64_t N = xd.numel() / D;
    auto out = torch::empty_like(xd);
    const double* xp = xd.data_ptr<double>();
    const double* wp = wd.data_ptr<double>();
    double* op = out.data_ptr<double>();
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < G; ++g) {
            const int64_t base = n * D + g * group_size;
            double ss = 0.0;
            for (int64_t d = 0; d < group_size; ++d) ss += xp[base + d] * xp[base + d];
            const double rms = std::sqrt(ss / static_cast<double>(group_size) + eps);
            for (int64_t d = 0; d < group_size; ++d) {
                op[base + d] = xp[base + d] / rms * wp[g * group_size + d];
            }
        }
    }
    return out;
}

double silu_s(double v) { return v / (1.0 + std::exp(-v)); }

// 把 h 的最后一维替换成 last，用于参考实现的输出形状。
std::vector<int64_t> out_sizes_hidden(const torch::Tensor& h, int64_t last) {
    auto s = h.sizes().vec();
    s[s.size() - 1] = last;
    return s;
}

std::pair<torch::Tensor, torch::Tensor> ref_hyper_connection(
    const torch::Tensor& h, const torch::Tensor& hc_norm_w, const torch::Tensor& down_w,
    const torch::Tensor& up_w, const torch::Tensor& inject_w, int64_t hc, int64_t hidden,
    int64_t lowrank, double eps) {
    auto hd = h.to(torch::kFloat64).contiguous();
    auto nw = hc_norm_w.to(torch::kFloat64).contiguous();
    auto dw = down_w.to(torch::kFloat64).contiguous();
    auto uw = up_w.to(torch::kFloat64).contiguous();
    auto iw = inject_w.to(torch::kFloat64).contiguous();
    const int64_t D = hc * hidden;
    const int64_t N = hd.numel() / D;

    const double* hp = hd.data_ptr<double>();
    const double* nwp = nw.data_ptr<double>();
    const double* dwp = dw.data_ptr<double>();
    const double* uwp = uw.data_ptr<double>();
    const double* iwp = iw.data_ptr<double>();

    auto mixed = torch::empty(out_sizes_hidden(h, hidden), hd.options());
    auto inj = torch::empty(out_sizes_hidden(h, hc), hd.options());
    double* mp = mixed.data_ptr<double>();
    double* ip = inj.data_ptr<double>();

    std::vector<double> hn(static_cast<size_t>(D));
    std::vector<double> low(static_cast<size_t>(lowrank));
    std::vector<double> up(static_cast<size_t>(D));
    std::vector<double> wv(static_cast<size_t>(D));

    for (int64_t n = 0; n < N; ++n) {
        // grouped rms norm
        for (int64_t g = 0; g < hc; ++g) {
            double ss = 0.0;
            for (int64_t d = 0; d < hidden; ++d) {
                const double v = hp[n * D + g * hidden + d];
                ss += v * v;
            }
            const double rms = std::sqrt(ss / static_cast<double>(hidden) + eps);
            for (int64_t d = 0; d < hidden; ++d) {
                hn[static_cast<size_t>(g * hidden + d)] =
                    hp[n * D + g * hidden + d] / rms * nwp[g * hidden + d];
            }
        }
        // down
        for (int64_t r = 0; r < lowrank; ++r) {
            double acc = 0.0;
            for (int64_t c = 0; c < D; ++c) acc += dwp[r * D + c] * hn[static_cast<size_t>(c)];
            low[static_cast<size_t>(r)] = silu_s(acc / static_cast<double>(hc));
        }
        // up + sigmoid
        for (int64_t r = 0; r < D; ++r) {
            double acc = 0.0;
            for (int64_t c = 0; c < lowrank; ++c) {
                acc += uwp[r * lowrank + c] * low[static_cast<size_t>(c)];
            }
            up[static_cast<size_t>(r)] = acc;
            wv[static_cast<size_t>(r)] = 1.0 / (1.0 + std::exp(-acc));
        }
        // mixed = mean over hc
        for (int64_t d = 0; d < hidden; ++d) {
            double acc = 0.0;
            for (int64_t g = 0; g < hc; ++g) {
                acc += wv[static_cast<size_t>(g * hidden + d)] *
                       hn[static_cast<size_t>(g * hidden + d)];
            }
            mp[n * hidden + d] = acc / static_cast<double>(hc);
        }
        // inj
        for (int64_t g = 0; g < hc; ++g) {
            double acc = 0.0;
            for (int64_t c = 0; c < D; ++c) acc += iwp[g * D + c] * hn[static_cast<size_t>(c)];
            ip[n * hc + g] = 2.0 / (1.0 + std::exp(-acc / static_cast<double>(hc)));
        }
    }
    return {mixed, inj};
}

torch::Tensor ref_moe(const torch::Tensor& x, const torch::Tensor& gate_w,
                      const torch::Tensor& gate_up_w, const torch::Tensor& down_w,
                      const torch::Tensor& shared_gate_w, const torch::Tensor& shared_up_w,
                      const torch::Tensor& shared_down_w,
                      const torch::Tensor& shared_expert_gate_w, int64_t E, int64_t top_k,
                      int64_t inter, int64_t hidden) {
    auto xd = x.to(torch::kFloat64).contiguous();
    auto gw = gate_w.to(torch::kFloat64).contiguous();
    auto guw = gate_up_w.to(torch::kFloat64).contiguous();
    auto dnw = down_w.to(torch::kFloat64).contiguous();
    auto sgw = shared_gate_w.to(torch::kFloat64).contiguous();
    auto suw = shared_up_w.to(torch::kFloat64).contiguous();
    auto sdw = shared_down_w.to(torch::kFloat64).contiguous();
    auto segw = shared_expert_gate_w.to(torch::kFloat64).contiguous();

    const int64_t N = xd.numel() / hidden;
    auto out = torch::zeros({N, hidden}, xd.options());
    const double* xp = xd.data_ptr<double>();
    const double* gwp = gw.data_ptr<double>();
    const double* guwp = guw.data_ptr<double>();
    const double* dnwp = dnw.data_ptr<double>();
    const double* sgwp = sgw.data_ptr<double>();
    const double* suwp = suw.data_ptr<double>();
    const double* sdwp = sdw.data_ptr<double>();
    const double* segwp = segw.data_ptr<double>();
    double* op = out.data_ptr<double>();

    std::vector<double> logits(static_cast<size_t>(E));
    std::vector<double> probs(static_cast<size_t>(E));
    std::vector<double> gu(static_cast<size_t>(2 * inter));
    std::vector<double> act(static_cast<size_t>(inter));
    std::vector<double> y(static_cast<size_t>(hidden));

    for (int64_t n = 0; n < N; ++n) {
        const double* xn = xp + n * hidden;
        // router
        double mx = -1e300;
        for (int64_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int64_t c = 0; c < hidden; ++c) acc += gwp[e * hidden + c] * xn[c];
            logits[static_cast<size_t>(e)] = acc;
            mx = std::max(mx, acc);
        }
        double sum = 0.0;
        for (int64_t e = 0; e < E; ++e) {
            probs[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - mx);
            sum += probs[static_cast<size_t>(e)];
        }
        for (int64_t e = 0; e < E; ++e) probs[static_cast<size_t>(e)] /= sum;

        // top-k（选择排序，稳定）
        std::vector<int64_t> sel(static_cast<size_t>(top_k), -1);
        std::vector<char> used(static_cast<size_t>(E), 0);
        for (int64_t k = 0; k < top_k; ++k) {
            int64_t best = -1;
            double bv = -1e300;
            for (int64_t e = 0; e < E; ++e) {
                if (used[static_cast<size_t>(e)]) continue;
                if (probs[static_cast<size_t>(e)] > bv) {
                    bv = probs[static_cast<size_t>(e)];
                    best = e;
                }
            }
            sel[static_cast<size_t>(k)] = best;
            used[static_cast<size_t>(best)] = 1;
        }
        double wsum = 0.0;
        for (int64_t k = 0; k < top_k; ++k) wsum += probs[static_cast<size_t>(sel[static_cast<size_t>(k)])];

        for (int64_t k = 0; k < top_k; ++k) {
            const int64_t e = sel[static_cast<size_t>(k)];
            const double w = probs[static_cast<size_t>(e)] / wsum;
            // gate_up
            for (int64_t r = 0; r < 2 * inter; ++r) {
                double acc = 0.0;
                for (int64_t c = 0; c < hidden; ++c) {
                    acc += guwp[(e * 2 * inter + r) * hidden + c] * xn[c];
                }
                gu[static_cast<size_t>(r)] = acc;
            }
            for (int64_t r = 0; r < inter; ++r) {
                act[static_cast<size_t>(r)] = silu_s(gu[static_cast<size_t>(r)]) *
                                              gu[static_cast<size_t>(inter + r)];
            }
            for (int64_t r = 0; r < hidden; ++r) {
                double acc = 0.0;
                for (int64_t c = 0; c < inter; ++c) {
                    acc += dnwp[(e * hidden + r) * inter + c] * act[static_cast<size_t>(c)];
                }
                op[n * hidden + r] += w * acc;
            }
        }

        // shared expert
        std::vector<double> sact(static_cast<size_t>(inter));
        for (int64_t r = 0; r < inter; ++r) {
            double a = 0.0, b = 0.0;
            for (int64_t c = 0; c < hidden; ++c) {
                a += sgwp[r * hidden + c] * xn[c];
                b += suwp[r * hidden + c] * xn[c];
            }
            sact[static_cast<size_t>(r)] = silu_s(a) * b;
        }
        double sgate = 0.0;
        for (int64_t c = 0; c < hidden; ++c) sgate += segwp[c] * xn[c];
        sgate = 1.0 / (1.0 + std::exp(-sgate));
        for (int64_t r = 0; r < hidden; ++r) {
            double acc = 0.0;
            for (int64_t c = 0; c < inter; ++c) {
                acc += sdwp[r * inter + c] * sact[static_cast<size_t>(c)];
            }
            op[n * hidden + r] += sgate * acc;
        }
    }
    return out;
}

std::pair<torch::Tensor, torch::Tensor> ref_deltanet(const torch::Tensor& q,
                                                     const torch::Tensor& k,
                                                     const torch::Tensor& v,
                                                     const torch::Tensor& g,
                                                     const torch::Tensor& beta,
                                                     const torch::Tensor& state, double eps) {
    auto qd = q.to(torch::kFloat64).contiguous();
    auto kd = k.to(torch::kFloat64).contiguous();
    auto vd = v.to(torch::kFloat64).contiguous();
    auto gd = g.to(torch::kFloat64).contiguous();
    auto bd = beta.to(torch::kFloat64).contiguous();
    auto sd = state.to(torch::kFloat64).contiguous();

    const int64_t B = qd.size(0), T = qd.size(1), Hq = qd.size(2), Dk = qd.size(3);
    const int64_t Hv = vd.size(2), Dv = vd.size(3);
    const int64_t rep = Hv / Hq;

    auto o = torch::zeros({B, T, Hv, Dv}, qd.options());
    auto S = sd.clone();

    const double* qp = qd.data_ptr<double>();
    const double* kp = kd.data_ptr<double>();
    const double* vp = vd.data_ptr<double>();
    const double* gp = gd.data_ptr<double>();
    const double* bp = bd.data_ptr<double>();
    double* op = o.data_ptr<double>();
    double* Sp = S.data_ptr<double>();

    auto l2 = [&](const double* base, int64_t D, std::vector<double>& dst) {
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) ss += base[d] * base[d];
        const double r = std::sqrt(ss + eps);
        for (int64_t d = 0; d < D; ++d) dst[static_cast<size_t>(d)] = base[d] / r;
    };

    std::vector<double> qn(static_cast<size_t>(Dk)), kn(static_cast<size_t>(Dk));
    std::vector<double> pred(static_cast<size_t>(Dv)), delta(static_cast<size_t>(Dv));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < Hv; ++h) {
                const int64_t hq = h / rep;
                const double* qbase = qp + ((b * T + t) * Hq + hq) * Dk;
                const double* kbase = kp + ((b * T + t) * Hq + hq) * Dk;
                const double* vbase = vp + ((b * T + t) * Hv + h) * Dv;
                l2(qbase, Dk, qn);
                l2(kbase, Dk, kn);
                const double gt = gp[(b * T + t) * Hv + h];
                const double bt = bp[(b * T + t) * Hv + h];
                double* Sh = Sp + (b * Hv + h) * Dk * Dv;
                // 衰减
                for (int64_t i = 0; i < Dk * Dv; ++i) Sh[i] *= std::exp(gt);
                // pred = S^T k
                for (int64_t j = 0; j < Dv; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < Dk; ++i) acc += Sh[i * Dv + j] * kn[static_cast<size_t>(i)];
                    pred[static_cast<size_t>(j)] = acc;
                }
                for (int64_t j = 0; j < Dv; ++j) delta[static_cast<size_t>(j)] = vbase[j] - pred[static_cast<size_t>(j)];
                // S += beta * k ⊗ delta
                for (int64_t i = 0; i < Dk; ++i) {
                    for (int64_t j = 0; j < Dv; ++j) {
                        Sh[i * Dv + j] += bt * kn[static_cast<size_t>(i)] * delta[static_cast<size_t>(j)];
                    }
                }
                // o = S^T q
                for (int64_t j = 0; j < Dv; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < Dk; ++i) acc += Sh[i * Dv + j] * qn[static_cast<size_t>(i)];
                    op[((b * T + t) * Hv + h) * Dv + j] = acc;
                }
            }
        }
    }
    return {o, S};
}

torch::Tensor ref_qsa(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                      const torch::Tensor& topk, double scale) {
    auto qd = q.to(torch::kFloat64).contiguous();
    auto kd = k.to(torch::kFloat64).contiguous();
    auto vd = v.to(torch::kFloat64).contiguous();
    auto td = topk.to(torch::kLong).contiguous();

    const int64_t B = qd.size(0), Hq = qd.size(1), T = qd.size(2), D = qd.size(3);
    const int64_t Hk = kd.size(1);
    const int64_t rep = Hq / Hk;
    const int64_t K = td.size(2);

    auto o = torch::zeros({B, Hq, T, D}, qd.options());
    const double* qp = qd.data_ptr<double>();
    const double* kp = kd.data_ptr<double>();
    const double* vp = vd.data_ptr<double>();
    const int64_t* tp = td.data_ptr<int64_t>();
    double* op = o.data_ptr<double>();

    std::vector<char> allow(static_cast<size_t>(T));
    std::vector<double> sc(static_cast<size_t>(T));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            const int64_t hk = h / rep;
            for (int64_t t = 0; t < T; ++t) {
                std::fill(allow.begin(), allow.end(), 0);
                if (K == 0) {
                    // 空 topk -> 全因果
                    for (int64_t j = 0; j <= t; ++j) allow[static_cast<size_t>(j)] = 1;
                } else {
                    for (int64_t kk = 0; kk < K; ++kk) {
                        const int64_t j = tp[(b * T + t) * K + kk];
                        if (j >= 0 && j <= t) allow[static_cast<size_t>(j)] = 1;
                    }
                    bool any = false;
                    for (int64_t j = 0; j < T; ++j) {
                        if (allow[static_cast<size_t>(j)]) {
                            any = true;
                            break;
                        }
                    }
                    if (!any) allow[static_cast<size_t>(t)] = 1;
                }
                double mx = -1e300;
                for (int64_t j = 0; j < T; ++j) {
                    if (!allow[static_cast<size_t>(j)]) {
                        sc[static_cast<size_t>(j)] = -1e300;
                        continue;
                    }
                    double acc = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        acc += qp[((b * Hq + h) * T + t) * D + d] *
                               kp[((b * Hk + hk) * T + j) * D + d];
                    }
                    sc[static_cast<size_t>(j)] = acc * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(j)]);
                }
                double sum = 0.0;
                for (int64_t j = 0; j < T; ++j) {
                    if (!allow[static_cast<size_t>(j)]) continue;
                    sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
                    sum += sc[static_cast<size_t>(j)];
                }
                for (int64_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j < T; ++j) {
                        if (!allow[static_cast<size_t>(j)]) continue;
                        acc += sc[static_cast<size_t>(j)] / sum *
                               vp[((b * Hk + hk) * T + j) * D + d];
                    }
                    op[((b * Hq + h) * T + t) * D + d] = acc;
                }
            }
        }
    }
    return o;
}

// ---------------------------------------------------------------------------
// 各算子测试
// ---------------------------------------------------------------------------
void test_rms_norm() {
    torch::manual_seed(0);
    auto x = torch::randn({2, 3, 8});
    auto w = torch::randn({8});
    check("rms_norm", qwen4::ops::rms_norm(x, w, 1e-6), ref_rms_norm(x, w, 1e-6));
}

void test_rms_norm_grouped() {
    torch::manual_seed(1);
    auto x = torch::randn({2, 4, 16});
    auto w = torch::randn({16});
    check("rms_norm_grouped", qwen4::ops::rms_norm_grouped(x, w, 4, 1e-6),
          ref_rms_norm_grouped(x, w, 4, 1e-6));
    // weight 为 [group_size] 时按组广播
    auto wg = torch::randn({4});
    auto want = ref_rms_norm_grouped(x, wg.repeat({4}), 4, 1e-6);
    check("rms_norm_grouped(bcast)", qwen4::ops::rms_norm_grouped(x, wg, 4, 1e-6), want);
}

void test_rms_norm_gated() {
    torch::manual_seed(2);
    auto x = torch::randn({2, 3, 8});
    auto z = torch::randn({2, 3, 8});
    auto w = torch::randn({8});
    auto zd = z.to(torch::kFloat64);
    auto want = ref_rms_norm(x, w, 1e-6) * (zd * torch::sigmoid(zd));
    check("rms_norm_gated", qwen4::ops::rms_norm_gated(x, z, w, 1e-6), want);
}

void test_hyper_connection() {
    torch::manual_seed(3);
    const int64_t hc = 2, hidden = 4, lowrank = 3;
    auto h = torch::randn({2, 3, hc * hidden});
    auto nw = torch::randn({hc * hidden});
    auto dw = torch::randn({lowrank, hc * hidden});
    auto uw = torch::randn({hc * hidden, lowrank});
    auto iw = torch::randn({hc, hc * hidden});
    auto got = qwen4::ops::hyper_connection(h, nw, dw, uw, iw, hc, hidden, lowrank, 1e-6);
    auto want = ref_hyper_connection(h, nw, dw, uw, iw, hc, hidden, lowrank, 1e-6);
    check("hyper_connection.mixed", got.mixed, want.first);
    check("hyper_connection.inj", got.inj, want.second);
}

void test_moe() {
    torch::manual_seed(4);
    const int64_t hidden = 4, inter = 3, E = 3, top_k = 2, N = 5;
    auto x = torch::randn({N, hidden});
    auto gw = torch::randn({E, hidden});
    auto guw = torch::randn({E, 2 * inter, hidden});
    auto dnw = torch::randn({E, hidden, inter});
    auto sgw = torch::randn({inter, hidden});
    auto suw = torch::randn({inter, hidden});
    auto sdw = torch::randn({hidden, inter});
    auto segw = torch::randn({1, hidden});
    auto got = qwen4::ops::moe_forward(x, gw, guw, dnw, sgw, suw, sdw, segw, E, top_k, inter,
                                       hidden, true);
    auto want = ref_moe(x, gw, guw, dnw, sgw, suw, sdw, segw, E, top_k, inter, hidden);
    check("moe_forward", got, want, 1e-5);
}

void test_deltanet() {
    torch::manual_seed(5);
    const int64_t B = 1, T = 3, Hq = 2, Hv = 4, Dk = 3, Dv = 3;
    auto q = torch::randn({B, T, Hq, Dk});
    auto k = torch::randn({B, T, Hq, Dk});
    auto v = torch::randn({B, T, Hv, Dv});
    auto g = -torch::rand({B, T, Hv});
    auto beta = torch::sigmoid(torch::randn({B, T, Hv}));
    auto state = torch::randn({B, Hv, Dk, Dv});
    auto got = qwen4::ops::gated_deltanet_recurrent(q, k, v, g, beta, state, 1e-6);
    auto want = ref_deltanet(q, k, v, g, beta, state, 1e-6);
    check("deltanet.o", got.o, want.first, 1e-5);
    check("deltanet.state", got.state, want.second, 1e-5);
}

void test_qsa() {
    torch::manual_seed(6);
    const int64_t B = 1, Hq = 2, Hk = 1, T = 4, D = 3;
    auto q = torch::randn({B, Hq, T, D});
    auto k = torch::randn({B, Hk, T, D});
    auto v = torch::randn({B, Hk, T, D});
    auto idx = torch::tensor({{{0, 0}, {0, 1}, {1, 2}, {2, 3}}}, torch::kLong);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    check("qsa_attention", qwen4::ops::qsa_attention(q, k, v, idx, scale),
          ref_qsa(q, k, v, idx, scale), 1e-5);
    // topk 含越界/未来位置 -> 被因果裁剪
    auto idx2 = torch::tensor({{{0, 3}, {0, 2}, {1, 3}, {2, 3}}}, torch::kLong);
    check("qsa_attention(clamp)", qwen4::ops::qsa_attention(q, k, v, idx2, scale),
          ref_qsa(q, k, v, idx2, scale), 1e-5);
    // 空 topk -> 退化为全因果
    auto empty = torch::zeros({B, T, 0}, torch::kLong);
    check("qsa_attention(causal)", qwen4::ops::qsa_attention(q, k, v, empty, scale),
          ref_qsa(q, k, v, empty, scale), 1e-5);
}

void test_ple() {
    torch::manual_seed(7);
    qwen4::ops::PleConfig cfg;
    cfg.ngram_size = 3;
    cfg.heads_per_ngram = 2;
    cfg.head_dim = 2;
    cfg.split_parts = 2;
    cfg.vocab_size_base = 1000;
    cfg.divisible_by = 8;
    cfg.seed = 7;

    const int64_t H = cfg.ngram_heads();  // 4
    auto ids_in = torch::tensor({{1, 5, 9, 2, 7}}, torch::kLong);  // [1,5]

    // --- 独立标量参考：n-gram 哈希 ---
    auto sizes = qwen4::ops::ple_head_vocab_sizes(cfg);
    auto offs = qwen4::ops::ple_head_offsets(cfg);
    auto splitmix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    std::vector<uint64_t> mult(3);
    for (int i = 0; i < 3; ++i) mult[static_cast<size_t>(i)] = splitmix(7ULL + static_cast<uint64_t>(i)) | 1ULL;

    auto want_ids = torch::zeros({1, 5, H}, torch::kLong);
    auto wp = want_ids.accessor<int64_t, 3>();
    auto ip = ids_in.accessor<int64_t, 2>();
    for (int64_t t = 0; t < 5; ++t) {
        for (int64_t o = 0; o < 2; ++o) {
            const int64_t n = o + 2;
            uint64_t mixed = 0;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t pos = t - (n - 1 - i);
                const uint64_t tok = pos >= 0 ? static_cast<uint64_t>(ip[0][pos]) : 0ULL;
                mixed ^= tok * mult[static_cast<size_t>(i)];
            }
            for (int64_t j = 0; j < cfg.heads_per_ngram; ++j) {
                const int64_t h = o * cfg.heads_per_ngram + j;
                wp[0][t][h] = static_cast<int64_t>(mixed % static_cast<uint64_t>(sizes[static_cast<size_t>(h)])) +
                              offs[static_cast<size_t>(h)];
            }
        }
    }
    auto got_ids = qwen4::ops::ple_ngram_ids(ids_in, cfg);
    check_int("ple_ngram_ids", got_ids, want_ids);

    // --- gather：构造 value=全局行号的表，gather 结果应等于 id ---
    int64_t total = 0;
    for (auto s : sizes) total += s;
    const int64_t rows_per_shard = (total + cfg.split_parts - 1) / cfg.split_parts;
    std::vector<torch::Tensor> shards;
    for (int64_t s = 0; s < cfg.split_parts; ++s) {
        auto sh = torch::empty({rows_per_shard, cfg.head_dim}, torch::kFloat32);
        auto sp = sh.data_ptr<float>();
        for (int64_t r = 0; r < rows_per_shard; ++r) {
            for (int64_t d = 0; d < cfg.head_dim; ++d) {
                sp[r * cfg.head_dim + d] = static_cast<float>(s * rows_per_shard + r);
            }
        }
        shards.push_back(sh);
    }
    auto emb = qwen4::ops::ple_embedding_gather(got_ids, shards, rows_per_shard);
    auto want_emb = got_ids.to(torch::kFloat32).repeat_interleave(cfg.head_dim, -1);
    check("ple_embedding_gather", emb, want_emb, 0.0);

    // --- 完整前向：形状 + 与朴素参考对比（conv 分支为 TODO，参考同样省略）---
    const int64_t hidden = 4, hc = 2, B = 1, T = 5;
    auto key_proj = torch::randn({hc * hidden, cfg.embed_dim()});
    auto value_proj = torch::randn({hidden, cfg.embed_dim()});
    auto norm_key = torch::randn({hc * hidden});
    auto norm_query = torch::randn({hc * hidden});
    auto h = torch::randn({B, T, hc * hidden});
    auto out = qwen4::ops::ple_forward(ids_in, shards, key_proj, value_proj, norm_key,
                                       norm_query, h, cfg, rows_per_shard, 1e-6);
    if (out.dim() == 3 && out.size(0) == B && out.size(1) == T && out.size(2) == hc * hidden) {
        report("ple_forward.shape", true, 0.0, 0.0, 0.0);
    } else {
        report("ple_forward.shape", false, 1.0, 1.0, 0.0);
    }

    // 参考：emb -> key/value -> gate -> gated
    auto embd = emb.to(torch::kFloat64);
    auto key = ref_rms_norm(torch::matmul(embd, key_proj.to(torch::kFloat64).t()), norm_key, 1e-6);
    auto value = torch::matmul(embd, value_proj.to(torch::kFloat64).t());
    auto nq = ref_rms_norm_grouped(h, norm_query, hidden, 1e-6);
    auto keyv = key.reshape({B, T, hc, hidden});
    auto nqv = nq.reshape({B, T, hc, hidden});
    auto gate = (keyv * nqv).sum(-1) / std::sqrt(static_cast<double>(hidden));
    auto want_out = (torch::sigmoid(gate).unsqueeze(-1) * value.unsqueeze(-2))
                        .reshape({B, T, hc * hidden});
    check("ple_forward", out, want_out, 1e-5);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== qwen4 ops smoke test ===\n");
    test_rms_norm();
    test_rms_norm_grouped();
    test_rms_norm_gated();
    test_hyper_connection();
    test_moe();
    test_deltanet();
    test_qsa();
    test_ple();
    std::printf("=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
