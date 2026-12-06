// Qwen4-35B-A3B 前向集成：权重加载 + 40 层 DecoderLayer + 贪心生成。
//
// 数值约定（与 transformers 的 modeling_qwen4_moe.py 对齐）：
//   * 权重按 [out, in] 存放，线性层 y = x @ W^T。
//   * 激活保持 bf16，算子内部升 fp32 再转回（见 ops.hpp）。
//   * Qwen4MoeTextRMSNorm 的权重在 checkpoint 里是零初始化，前向用 (1 + w)；
//     加载时对这类 norm 预加 1 并转 fp32（见 load(..., plus_one=true)）。
//   * PLE 的 n-gram 哈希使用 checkpoint 里的 layer_multipliers / offsets /
//     vocab_sizes buffer，而不是 ops 里按 seed 推导的近似表。
//   * ops::gated_deltanet_recurrent / chunk_gated_delta_rule 都不做 reference 的
//     q /= sqrt(Dk) 缩放；q 只影响输出不影响状态，这里统一在输出上补偿。
//   * GDN 的 T=1（decode）走逐 token 递推；prefill 默认 T >= 128 走分块 UT 变换
//     （ops::chunk_gated_delta_rule，与递推数学等价），更短的走递推。
//     QWEN4_GDN_RECURRENT=1 强制全走递推，QWEN4_GDN_CHUNK_MIN=0 强制 T>1 全走分块，
//     QWEN4_GDN_CHUNK 设 chunk 大小（默认 64）。
//   * decode 状态的更新一律原地写回（copy_ / scatter_ / zero_），不替换张量句柄：
//     forward_step_batch_argmax 把参与批处理的 DecodeState 绑定成 BatchState 的
//     行视图后，单序列 API 与批处理 API 可以交替作用于同一份存储。
//   * 批处理 decode 默认捕获成 CUDA Graph（见「CUDA Graph」一节与 graph.hpp）：状态放在
//     长期持有的 arena 里按行绑定，PLE 的 n-gram gather 在主机上算好作为静态输入，
//     QSA 对全容量 K/V 做 mask 注意力，argmax 在图内算、replay 后只拷回 B 个 int64。
//     QWEN4_CUDA_GRAPH=0 关闭，回到逐算子 eager 路径（A/B 对照）。
//   * T <= indexer_budget 时 QSA indexer 会选中全部因果 token，等价于全因果
//     注意力，因此小 T 直接走全因果；T > indexer_budget 时默认仍走全因果，
//     QWEN4_QSA_SPARSE=1 开启 indexer 选块 + 稀疏注意力（见 qsa_indexer.hpp）。
//   * 分块 prefill（Engine::forward_prefill_chunk）：一块 T 个 token 续接到已处理的
//     seq_offset 个 token 之后。step=false 的路径按 seq_offset 区分：0 = 从空状态整段
//     prefill（与原来完全相同），>0 = causal conv 用 state 里的历史左填充、GDN 以
//     state.gdn_state 为初值、QSA 的 K/V 写到 [seq_offset, seq_offset+T) 且本块 query
//     看得见 cache[:seq_offset+T]（见 qsa_attention_cont）。
#include "model.hpp"

#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <torch/torch.h>
#include <torch/csrc/autograd/profiler.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "graph.hpp"
#include "ops.hpp"
#if defined(QWEN4_ENABLE_CUDA_KERNELS)
#include "kernels/causal_conv.cuh"
#endif
#include "qsa_indexer.hpp"
#include "tp.hpp"

namespace qwen4 {
namespace {

using torch::Tensor;

// TP 调试落盘时给文件名加 rank 后缀，避免多进程互相覆盖。
int g_tp_rank = 0;
int g_tp_world = 1;

// prefill 时 QSA 全因果注意力的 query 分块阈值/块大小。
// T <= 阈值走 ops::qsa_attention（与全量重算逐位一致）；T 更大时按 query
// 分块，把 [B,Hq,T,T] 分数矩阵的显存从 O(T^2) 降到 O(chunk*T)。
// 批量 prefill 的 T 分块大小（12×64K 整段隐状态放不下，按块推进）。
constexpr int64_t kPrefillBatchChunk = 4096;
constexpr int64_t kQsaChunkThreshold = 2048;
constexpr int64_t kQsaChunkSize = 1024;

// CUDA Graph 的 B 桶：批大小 B 向上取到第一个 >= B 的桶，不足的行用占位输入补齐。
constexpr int64_t kGraphBuckets[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

std::string shape_str(const std::vector<int64_t>& shape) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) os << ", ";
        os << shape[i];
    }
    os << ']';
    return os.str();
}

torch::ScalarType scalar_type(DType dt) {
    switch (dt) {
        case DType::F32: return torch::kFloat32;
        case DType::F16: return torch::kFloat16;
        case DType::BF16: return torch::kBFloat16;
        case DType::I64: return torch::kInt64;
        case DType::I32: return torch::kInt32;
        case DType::I16: return torch::kInt16;
        case DType::I8: return torch::kInt8;
        case DType::U8: return torch::kUInt8;
        case DType::BOOL: return torch::kBool;
        default: throw std::runtime_error("unsupported dtype");
    }
}

torch::Device parse_device(const std::string& s) {
    if (s == "cpu") return torch::Device(torch::kCPU);
    if (s.rfind("cuda", 0) == 0) {
        int idx = 0;
        const auto pos = s.find(':');
        if (pos != std::string::npos) idx = std::stoi(s.substr(pos + 1));
        TORCH_CHECK(torch::cuda::is_available(), "device=cuda 但当前环境没有可用 CUDA");
        return torch::Device(torch::kCUDA, idx);
    }
    throw std::runtime_error("unknown device: " + s + " (支持 cpu | cuda | cuda:N)");
}

// y = x @ W^T，W: [out, in]
Tensor linear_fwd(const Tensor& x, const Tensor& w) { return torch::matmul(x, w.t()); }

// rowwise 线性层：TP>1 时权重以 fp32 保存，部分和在 fp32 上累加后再转回 bf16，
// 避免 bf16 分片求和的精度损失（TP=1 时权重仍是 bf16，走原路径）。
Tensor linear_fwd_out(const Tensor& x, const Tensor& w) {
    if (w.scalar_type() == torch::kFloat32) {
        return torch::matmul(x.to(torch::kFloat32), w.t());
    }
    return linear_fwd(x, w);
}

// 因果 depthwise conv1d + 可选 silu。
//   x: [B, T, C]，w: [C, 1, K]
// 与 reference 的 causal_conv1d_fn 一致：左填充 (K-1)*dilation，取前 T 个输出。
Tensor causal_conv1d(const Tensor& x, const Tensor& w, int64_t dilation, bool silu) {
#if defined(QWEN4_ENABLE_CUDA_KERNELS)
    // 自定义 sm80 depthwise conv kernel：一次 pass、bf16 读、fp32 累加，省掉 fp32 转换与 unfold。
    if (qwen4::kernels::causal_conv_cuda_ok(x, w, dilation) &&
        std::getenv("QWEN4_NO_CONV_KERNEL") == nullptr) {
        return qwen4::kernels::causal_conv1d_cuda(x, w, Tensor(), dilation, silu);
    }
#endif
    const int64_t K = w.size(2);
    const int64_t pad = (K - 1) * dilation;
    const int64_t C = x.size(-1);
    auto xt = x.transpose(1, 2).to(torch::kFloat32);  // [B, C, T]
    auto wt = w.to(torch::kFloat32);                  // [C, 1, K]
    auto y = torch::conv1d(xt, wt, std::nullopt, {1}, {pad}, {dilation}, C);
    y = y.narrow(2, 0, x.size(1));
    if (silu) y = y * torch::sigmoid(y);
    return y.transpose(1, 2).to(x.scalar_type());
}

// 带历史的因果 depthwise conv1d：把 conv_state（x 之前的最后 span 个 token）作为左填充。
//   x: [B, T, C]，conv_state: [B, span, C]（原地更新），w: [C, 1, K]，span = (K-1)*dilation
// 历史拼到本块前面后复用与 prefill 完全相同的 causal_conv1d，取最后 T 个输出：第 t 个
// 输出只用 conv_state 与 x[..t]，与整段从零左填充的结果逐位一致。decode（T=1）与
// 分块 prefill（T>1）共用。
Tensor causal_conv1d_cont(const Tensor& x, Tensor& conv_state, const Tensor& w,
                          int64_t dilation, bool silu) {
    const int64_t K = w.size(2);
    const int64_t span = (K - 1) * dilation;
    const int64_t T = x.size(1);
    TORCH_CHECK(T >= 1, "causal_conv1d_cont: T 至少为 1");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == span &&
                    conv_state.size(2) == x.size(2),
                "causal_conv1d_cont: conv_state 应为 [B, ", span, ", ", x.size(2), "]");
#if defined(QWEN4_ENABLE_CUDA_KERNELS)
    if (qwen4::kernels::causal_conv_cuda_ok(x, w, dilation) && conv_state.is_contiguous() &&
        std::getenv("QWEN4_NO_CONV_KERNEL") == nullptr) {
        auto y = qwen4::kernels::causal_conv1d_cuda(x, w, conv_state, dilation, silu);
        // 原地写回 conv_state（可能是 BatchState 某一行的视图）：新历史 = (state‖x) 的最后 span 个 token。
        if (T >= span) {
            conv_state.copy_(x.narrow(1, T - span, span));
        } else {
            auto tail = torch::cat({conv_state, x}, /*dim=*/1).narrow(1, T, span);
            conv_state.copy_(tail);
        }
        return y;
    }
#endif
    auto window = torch::cat({conv_state, x}, /*dim=*/1);  // [B, span+T, C]
    auto y = causal_conv1d(window, w, dilation, silu);     // [B, span+T, C]
    // 原地写回：conv_state 可能是 BatchState 某一行的视图，替换句柄会让绑定失效。
    conv_state.copy_(window.narrow(1, T, span));
    return y.narrow(1, span, T);
}

// 单 token 的因果 depthwise conv1d 增量更新（decode 用），即 causal_conv1d_cont 的 T=1。
//   x: [B, 1, C]，conv_state: [B, (K-1)*dilation, C]（原地更新），w: [C, 1, K]
Tensor causal_conv1d_step(const Tensor& x, Tensor& conv_state, const Tensor& w,
                          int64_t dilation, bool silu) {
    TORCH_CHECK(x.size(1) == 1, "causal_conv1d_step: 需要 T=1");
    return causal_conv1d_cont(x, conv_state, w, dilation, silu);
}

// 从 prefill 的 pre-conv 输入里取最后 (K-1)*dilation 个 token 作为 conv 历史。
Tensor conv_state_from(const Tensor& x_pre, int64_t dilation, int64_t K) {
    const int64_t span = (K - 1) * dilation;
    const int64_t T = x_pre.size(1);
    if (T >= span) return x_pre.narrow(1, T - span, span).contiguous();
    auto pad = torch::zeros({x_pre.size(0), span - T, x_pre.size(2)}, x_pre.options());
    return torch::cat({pad, x_pre}, /*dim=*/1).contiguous();
}

// 单 query 的 QSA 注意力（decode 用），一次处理 B 个序列各自的 query。
//   q: [B, Hq, 1, D]，kc/vc: [B, Hk, capacity, D]，positions: [B, 1]
// 序列 b 只允许 key_pos <= position_b，其余位置用 -inf 屏蔽（softmax 结果与
// 只对该序列的有效前 pos+1 列做 softmax 完全一致）；实际只算最长的 kv_len 列。
// GQA 用 view 广播而不是物化 repeat 后的 K/V。fp32 计算，输出转回 q 的 dtype。
// decode 注意力：q [B,Hq,1,D] 对 KV cache 前 kv_len 个 key，SDPA bf16（GQA 由 kernel 处理）。
// mask_always：B == 1 时也走 mask 路径。批处理 decode（eager 与 CUDA Graph）对全容量 K/V
// 做 mask 注意力；eager 单序列 step() 按 kv_len narrow 且不加 mask。
Tensor qsa_attention_decode(const Tensor& q, const Tensor& kc, const Tensor& vc,
                            const Tensor& positions, int64_t kv_len, double scale,
                            bool mask_always, bool allow_same_pos) {
    const int64_t B = q.size(0), Hq = q.size(1);
    const int64_t Hk = kc.size(1);
    TORCH_CHECK(Hq % Hk == 0, "qsa_attention_decode: Hq 必须是 Hk 的整数倍");
    TORCH_CHECK(kv_len > 0 && kv_len <= kc.size(2), "qsa_attention_decode: kv_len 越界");
    auto k = kc.narrow(2, 0, kv_len);  // [B, Hk, L, D]
    auto v = vc.narrow(2, 0, kv_len);
    if (B == 1 && !mask_always) {
        // 单序列：所有已写入的 key 都可见，无需 mask，走 flash kernel。
        return torch::scaled_dot_product_attention(q, k, v, {}, 0.0, /*is_causal=*/false, scale,
                                                   Hq != Hk);
    }
    // 批内所有序列 position 相同（连续批处理的常态）时无需 mask：走 flash kernel，
    // GQA 由 kernel 原生处理。带 mask 的 SDPA 会落到 math 后端并把 K/V 展开成
    // [B, Hq, L, D]（B=12、L=131072 时每层 6.4 GB），是服务端 decode 慢 5 倍的主因。
    // allow_same_pos：调用方已确认本步批内 position 全相同（且不在 CUDA Graph 捕获中）。
    if (allow_same_pos) {
        return torch::scaled_dot_product_attention(q, k, v, {}, 0.0, /*is_causal=*/false, scale,
                                                   Hq != Hk);
    }
    // positions[b] 是序列 b 当前 token 的 KV 下标（已写入），可见范围 key_pos <= position_b。
    // 逐 KV 头手写注意力：SDPA 的 math 后端在 GQA + mask 时会把 K/V 物化成 [B,Hq,L,D]
    // （B=12、L=131072 时每层 6.4 GB），这里按 KV 头切片做 matmul，K/V 只按 [B,1,L,D] 读。
    const int64_t rep = Hq / Hk;
    auto cols = torch::arange(kv_len, torch::TensorOptions().dtype(torch::kLong).device(q.device()))
                    .view({1, 1, 1, kv_len});
    auto allow = cols <= positions.reshape({B, 1, 1, 1});  // [B,1,1,L] bool
    // K/V 保持 bf16（转 fp32 会把 [B,Hk,L,D] 放大一倍，B=12/L=131072 时每层 3.2 GB）；
    // 只有分数矩阵转 fp32 做 mask + softmax。
    auto o = torch::empty({B, Hq, 1, q.size(3)}, q.options());
    for (int64_t h = 0; h < Hk; ++h) {
        auto qh = q.narrow(1, h * rep, rep);            // [B, rep, 1, D] bf16
        auto kh = k.narrow(1, h, 1);                    // [B, 1, L, D] bf16
        auto vh = v.narrow(1, h, 1);
        auto sc = torch::matmul(qh, kh.transpose(-1, -2)).to(torch::kFloat32) * scale;
        sc = sc.masked_fill(allow.logical_not(), -std::numeric_limits<double>::infinity());
        auto at = torch::softmax(sc, /*dim=*/-1).to(q.scalar_type());
        o.narrow(1, h * rep, rep).copy_(torch::matmul(at, vh));
    }
    return o;
}

// prefill 全因果注意力（长上下文用）：SDPA bf16 causal，flash kernel 内部 O(T) 显存，
// 不再物化 [B,Hq,T,T] 分数矩阵。chunk 参数保留仅为调用签名兼容（忽略）。
Tensor qsa_attention_chunked(const Tensor& q, const Tensor& k, const Tensor& v,
                             double scale, int64_t /*chunk*/) {
    const int64_t Hq = q.size(1), Hk = k.size(1);
    TORCH_CHECK(Hq % Hk == 0, "qsa_attention_chunked: Hq 必须是 Hk 的整数倍");
    return torch::scaled_dot_product_attention(q, k, v, {}, 0.0, /*is_causal=*/true, scale,
                                               Hq != Hk);
}

// 分块 prefill 的 QSA 注意力：本块 n 个 query（全局位置 pos..pos+n-1）对 K/V cache 的
// [0, pos+n) 做「块内因果」注意力（query i 只看得见 key_pos <= pos+i 的 key）。
//   q: [B, Hq, n, D]，kc/vc: [B, Hk, capacity, D]（本块的 K/V 已写到 [pos, pos+n)）
// 拆成两段 flash kernel 再按 log-sum-exp 合并：
//   前缀段  q × K[0:pos)      （无 mask）
//   本段    q × K[pos:pos+n)  （is_causal）
//   o = o_a·exp(lse_a - lse) + o_b·exp(lse_b - lse)，lse = logaddexp(lse_a, lse_b)
// 不用显式 attn_mask：Hq != Hk 时带 mask 的 SDPA 会落到 math backend，物化
// [B,Hq,n,pos+n] 的分数矩阵（n=4096、pos+n=64K 时 >17 GB），且慢 3 倍以上。
// 与整段 causal flash 不逐位相同（两段输出各自先舍入到 bf16 再合并），差异在 1e-3 量级。
// 非 CUDA 设备没有 flash kernel，退回显式 mask。
Tensor qsa_attention_cont(const Tensor& q, const Tensor& kc, const Tensor& vc, int64_t pos,
                          double scale) {
    const int64_t Hq = q.size(1), Hk = kc.size(1), n = q.size(2);
    TORCH_CHECK(pos > 0 && pos + n <= kc.size(2), "qsa_attention_cont: pos/n 越界");
    if (!q.device().is_cuda()) {
        auto k = kc.narrow(2, 0, pos + n);
        auto v = vc.narrow(2, 0, pos + n);
        const auto i64 = torch::TensorOptions().dtype(torch::kLong).device(q.device());
        auto cols = torch::arange(pos + n, i64).view({1, 1, 1, pos + n});
        auto rows = (pos + torch::arange(n, i64)).view({1, 1, n, 1});
        auto allow = cols <= rows;  // [1, 1, n, pos+n] bool，广播到 [B, 1, n, pos+n]
        return torch::scaled_dot_product_attention(q, k, v, allow, 0.0, /*is_causal=*/false,
                                                   scale, Hq != Hk);
    }
    auto flash = [&](const Tensor& k, const Tensor& v, bool causal) {
        auto r = at::_scaled_dot_product_flash_attention(q, k, v, /*dropout_p=*/0.0, causal,
                                                         /*return_debug_mask=*/false, scale);
        return std::make_pair(std::get<0>(r), std::get<1>(r));
    };
    auto [oa, la] = flash(kc.narrow(2, 0, pos), vc.narrow(2, 0, pos), /*causal=*/false);
    auto [ob, lb] = flash(kc.narrow(2, pos, n), vc.narrow(2, pos, n), /*causal=*/true);
    auto lse = torch::logaddexp(la, lb);  // [B, Hq, n] fp32
    auto wa = (la - lse).exp().unsqueeze(-1);
    auto wb = (lb - lse).exp().unsqueeze(-1);
    return (oa.to(torch::kFloat32) * wa + ob.to(torch::kFloat32) * wb).to(q.scalar_type());
}

// 部分 RoPE（rotary_dim 维），q: [B, Hq, T, D]，k: [B, Hk, T, D]。
// positions: [B, T]，批处理 decode 时每个序列用自己的 position。
// 文本场景下 M-RoPE 的三个 grid 位置相同，退化为标准 RoPE。
void apply_rope(Tensor& q, Tensor& k, int64_t rotary_dim, double theta, const Tensor& positions) {
    const int64_t half = rotary_dim / 2;
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto inv_freq =
        1.0 / torch::pow(theta, torch::arange(0, rotary_dim, 2, f32) / static_cast<double>(rotary_dim));
    auto freqs = positions.to(torch::kFloat32).unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0);  // [B, T, half]
    auto cos = torch::cat({freqs.cos(), freqs.cos()}, -1).to(q.scalar_type());        // [B, T, rotary_dim]
    auto sin = torch::cat({freqs.sin(), freqs.sin()}, -1).to(q.scalar_type());
    auto cos4 = cos.unsqueeze(1);  // [B, 1, T, rotary_dim]
    auto sin4 = sin.unsqueeze(1);
    auto rot = [&](Tensor& t) {
        auto rope = t.narrow(-1, 0, rotary_dim);
        auto nope = t.narrow(-1, rotary_dim, t.size(-1) - rotary_dim);
        auto x1 = rope.narrow(-1, 0, half);
        auto x2 = rope.narrow(-1, half, half);
        auto rotated = torch::cat({-x2, x1}, -1);
        auto out = rope * cos4 + rotated * sin4;
        t = torch::cat({out, nope}, -1);
    };
    rot(q);
    rot(k);
}

// QWEN4_PROFILE_LAYERS=1：按层 / 子块打印耗时（每处同步一次，只用于定位热点）。
bool profile_layers() {
    static const bool on = std::getenv("QWEN4_PROFILE_LAYERS") != nullptr;
    return on;
}
double ms_between(const std::chrono::steady_clock::time_point& a,
                  const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::vector<int64_t> to_int64_vec(const Tensor& t) {
    auto c = t.to(torch::kCPU).to(torch::kInt64).contiguous();
    std::vector<int64_t> out(static_cast<size_t>(c.numel()));
    if (!out.empty()) std::memcpy(out.data(), c.data_ptr<int64_t>(), out.size() * sizeof(int64_t));
    return out;
}

// 前向读写的解码状态：指向 DecodeState（单序列，B=1）或 BatchState（批处理，B>=1）
// 里同名的张量字段，不拷贝数据。所有状态更新都经这些指针原地写回。
struct StateRef {
    std::vector<Tensor>* gdn_state;
    std::vector<Tensor>* gdn_conv;
    std::vector<Tensor>* qsa_k;
    std::vector<Tensor>* qsa_v;
    std::vector<Tensor>* qsa_ckpt;
    std::vector<Tensor>* qsa_itail;
    Tensor* ple_conv;
};

template <class S>
StateRef state_ref(S& s) {
    return {&s.gdn_state, &s.gdn_conv, &s.qsa_k, &s.qsa_v, &s.qsa_ckpt, &s.qsa_itail,
            &s.ple_conv};
}

// 调试：QWEN4_DUMP_DIR 设置时把中间张量落盘（name.f32 + name.shape）。
// TP>1 时文件名追加 .r<rank>，避免多进程互相覆盖。
std::string dump_base(const std::string& name) {
    const char* dir = std::getenv("QWEN4_DUMP_DIR");
    if (dir == nullptr || *dir == '\0') return std::string();
    std::string base = std::string(dir) + "/" + name;
    if (g_tp_world > 1) base += ".r" + std::to_string(g_tp_rank);
    return base;
}

void debug_dump(const std::string& name, const Tensor& t) {
    const std::string base = dump_base(name);
    if (base.empty()) return;
    auto c = t.to(torch::kCPU).to(torch::kFloat32).contiguous();
    {
        std::ofstream out(base + ".f32", std::ios::binary);
        out.write(reinterpret_cast<const char*>(c.data_ptr<float>()),
                  static_cast<std::streamsize>(c.numel() * sizeof(float)));
    }
    {
        std::ofstream out(base + ".shape");
        for (int64_t d : c.sizes()) out << d << ' ';
        out << '\n';
    }
}

// env 指定目录环境变量（默认 QWEN4_DUMP_DIR；QWEN4_QSA_DUMP_IDX 只落盘索引）。
void debug_dump_i64(const std::string& name, const Tensor& t, const char* env = "QWEN4_DUMP_DIR") {
    std::string base;
    if (const char* dir = std::getenv(env); dir != nullptr && *dir != '\0') {
        base = std::string(dir) + "/" + name;
        if (g_tp_world > 1) base += ".r" + std::to_string(g_tp_rank);
    }
    if (base.empty()) return;
    auto c = t.to(torch::kCPU).to(torch::kInt64).contiguous();
    {
        std::ofstream out(base + ".i64", std::ios::binary);
        out.write(reinterpret_cast<const char*>(c.data_ptr<int64_t>()),
                  static_cast<std::streamsize>(c.numel() * sizeof(int64_t)));
    }
    {
        std::ofstream out(base + ".shape");
        for (int64_t d : c.sizes()) out << d << ' ';
        out << '\n';
    }
}

int64_t read_eos_token_id(const std::filesystem::path& dir) {    std::ifstream in(dir / "config.json");
    if (!in) return -1;
    nlohmann::json root;
    try {
        in >> root;
    } catch (...) {
        return -1;
    }
    const nlohmann::json* t = &root;
    if (root.contains("text_config")) t = &root["text_config"];
    auto it = t->find("eos_token_id");
    if (it == t->end() || it->is_null()) return -1;
    if (it->is_array()) {
        if (it->empty()) return -1;
        return (*it)[0].get<int64_t>();
    }
    return it->get<int64_t>();
}

// ---------------------------------------------------------------------------
// 权重结构
// ---------------------------------------------------------------------------

struct HcWeights {
    Tensor norm;    // [hc*hidden] fp32，已加 1
    Tensor down;    // [lowrank, hc*hidden]
    Tensor up;      // [hc*hidden, lowrank]
    Tensor inject;  // [hc, hc*hidden]；mixer 用零张量占位
};

struct LayerWeights {
    HcWeights attn_hc;
    HcWeights mlp_hc;

    // MoE
    Tensor moe_gate;         // [E, hidden]
    Tensor experts_gate_up;  // [E, 2*inter, hidden]
    Tensor experts_down;     // [E, hidden, inter]
    Tensor shared_gate;      // [inter, hidden]
    Tensor shared_up;        // [inter, hidden]
    Tensor shared_down;      // [hidden, inter]
    Tensor shared_expert_gate;  // [1, hidden]

    bool is_linear = true;
    // Gated DeltaNet
    Tensor in_proj_qkv, in_proj_z, in_proj_b, in_proj_a;
    Tensor conv1d;   // [conv_dim, 1, K]
    Tensor A_log;    // [Hv]
    Tensor dt_bias;  // [Hv]
    Tensor gdn_norm; // [Dv]
    Tensor out_proj; // [hidden, Hv*Dv]
    // QSA
    Tensor q_proj, k_proj, v_proj, o_proj;
    Tensor q_norm, k_norm;  // [head_dim] fp32，已加 1
    Tensor indexer_qk, indexer_q_norm, indexer_k_norm;

    // PLE（仅 layer 2，1-indexed）
    bool has_ple = false;
    Tensor ple_key_proj, ple_value_proj;
    Tensor ple_norm_key, ple_norm_query, ple_norm_conv;  // fp32，已加 1
    Tensor ple_conv1d;                                   // [hc*hidden, 1, K]
    std::vector<Tensor> ple_shards;                      // 128 × [rows, head_dim]，常驻 CPU
};

struct Weights {
    Tensor embed;    // [V, hidden]
    Tensor lm_head;  // [V, hidden]
    HcWeights mixer;
    std::vector<LayerWeights> layers;
};

struct PleMeta {
    int64_t ngram_size = 3;
    int64_t heads_per_ngram = 8;
    int64_t ngram_heads = 16;
    int64_t head_dim = 128;
    int64_t eos = -1;
    int64_t rows_per_shard = 0;
    // TP：n-gram 表按全局行区间切分，本 rank 持有 [row_base, row_base+rows_local)。
    int64_t total_rows = 0;
    int64_t rows_local = 0;
    int64_t row_base = 0;
    std::vector<int64_t> mult;         // [ngram_size]
    std::vector<int64_t> offsets;      // [ngram_heads]
    std::vector<int64_t> vocab_sizes;  // [ngram_heads]
};

}  // namespace

// ---------------------------------------------------------------------------
// Engine::Impl
// ---------------------------------------------------------------------------

struct Engine::Impl {
    TextConfig cfg;
    EngineOptions opts;
    WeightIndex index;  // 必须比 w 先声明：w 里的 Tensor 是 mmap 上的 view
    std::vector<std::string> problems;
    size_t index_tensors = 0;
    size_t index_bytes = 0;

    TpContext tp;
    int64_t tp_rank = 0;
    int64_t tp_world = 1;

    torch::Device device{torch::kCPU};
    int64_t eos_token_id = -1;

    Weights w;
    PleMeta ple;
    int64_t ple_layer = -1;

    // GDN 分块 prefill：T >= gdn_chunk_min 时走分块，更短的 prompt 走逐 token 递推
    // （与历史实现逐位一致，且短 prompt 的递推开销很小）。两条路径数学等价，只在
    // fp32 舍入层面不同；模型对 bf16 舍入极其敏感，tests/golden 的 64-token 门限
    // 落在这一噪声带内，所以默认让 64-token 口径继续走递推。
    //   QWEN4_GDN_CHUNK      chunk 大小（默认 64）
    //   QWEN4_GDN_CHUNK_MIN  分块的最小序列长度（默认 128；0 = 除 T=1 外全部走分块）
    //   QWEN4_GDN_RECURRENT=1  强制全部走递推（A/B 对照）
    int64_t gdn_chunk = 128;  // 融合 kernel（gdn_chunk.cu）后 C=128 比 C=256 整函数快 21% 且省一半显存；C=64 不支持
    int64_t gdn_chunk_min = 128;
    bool gdn_force_recurrent = false;

    // QSA indexer：T > budget 时只对 indexer 选中的压缩块做注意力（见 qsa_indexer.hpp）。
    // 需要显式开启：QWEN4_QSA_SPARSE=1（默认全因果）。当前基于 cuDNN + 逐 query 索引的实现
    // 在 64K prefill 上仍慢于全因果（并集 ~1.7x 浪费、plan 开销），decode 的收益要靠
    // CUDA Graph 才能体现；待自定义块稀疏 kernel 落地后再改默认值。
    //   QWEN4_QSA_DENSE=1       强制全因果（优先于 QWEN4_QSA_SPARSE）
    //   QWEN4_QSA_DUMP_IDX=DIR  把每层选出的 token 索引落盘（idx_l<layer>_<tag>.i64 / .shape）
    //   QWEN4_QSA_DUMP_STAT=DIR 追加每行 [正分块数, 第 k 名分数, 选中块平均分]
    //   QWEN4_QSA_SCORE_FP32=1  indexer 打分用 fp32 matmul（与 reference 相同，慢约 5 倍）
    //   QWEN4_QSA_PROFILE=1     稀疏 prefill 注意力的分段计时
    qsa::IndexerConfig icfg;
    bool qsa_force_dense = true;
    // 本步批内所有序列 position 是否相同（step_batch 每步算一次，避免逐层主机同步）。
    bool step_same_pos = false;

    // ---- CUDA Graph（批处理 decode）----
    // 每步 decode 的 CPU 侧 launch 开销主导耗时（算子数与 B 无关），把一步前向捕获成
    // CUDA Graph 后 replay 只有一次 launch。要点（机制见 graph.hpp）：
    //   * 解码状态放在长期持有的 arena_（[graph_rows_, ...] 的 BatchState）里：每个参与过
    //     批处理的 DecodeState 绑定到其中一行并保持不动，批处理成员变化时只把新加入的
    //     序列拷进 [0, B) 内的空闲行（slot >= B 的也下移），而不是整体重新拼接；
    //   * 按 B 分桶（kGraphBuckets），[B, bucket) 用占位行（token / position / PLE 嵌入为 0，
    //     结果丢弃）；arena 的 K/V 容量按 256 起的 2 倍桶预分配，扩容即丢弃全部图重捕；
    //   * QSA 对全容量 K/V 做 mask 注意力（key_pos <= positions[b]），不按 kv_len narrow；
    //   * PLE n-gram 表常驻主机：n-gram id 与行 gather 在 CPU 上算，结果作为静态输入
    //     （固定页内存 -> non_blocking H2D）在 replay 前拷入；
    //   * argmax 在图内算，replay 后只拷回 B 个 int64（本步唯一的同步点）。
    // graphs_ 为空表示未启用（QWEN4_CUDA_GRAPH=0、非 CUDA 设备、TP>1、调试落盘 / 分层计时）；
    // capture 失败则 graph_broken_ 置位，永久回退 eager。
    std::unique_ptr<GraphCache> graphs_;
    bool graph_broken_ = false;
    int64_t graph_rows_ = 32;             // arena 行数 = 可用的最大桶
    std::shared_ptr<BatchState> arena_;   // [graph_rows_, ...]，所有已捕获的图都读写它
    std::vector<int64_t> arena_row_gen_;  // 每行最近一次分配的代数
    std::unordered_set<int64_t> graph_failed_buckets_;  // capture 时 OOM 的桶（只对该桶回退 eager）
    int64_t graph_steps_ = 0;              // 走过图路径（含回退）的步数，用于扩容 OOM 的退避
    int64_t arena_oom_until_ = 0;          // 在此步数之前不再尝试 arena 扩容

    bool loaded = false;
    size_t load_tensors = 0;
    size_t load_bytes = 0;
    double load_seconds = 0.0;

    Impl(const std::filesystem::path& dir, EngineOptions o)
        : cfg(load_text_config(dir)), opts(o), index(dir) {
        device = parse_device(opts.device);
        tp.init(opts.tp, device, opts.devices);
        tp_rank = tp.rank();
        tp_world = tp.world();
        device = tp.device();
        g_tp_rank = static_cast<int>(tp_rank);
        g_tp_world = static_cast<int>(tp_world);
        eos_token_id = read_eos_token_id(dir);
        if (const char* cs = std::getenv("QWEN4_GDN_CHUNK")) {
            const int64_t n = std::atoll(cs);
            if (n > 0) gdn_chunk = n;
        }
        if (const char* cs = std::getenv("QWEN4_GDN_CHUNK_MIN")) {
            const int64_t n = std::atoll(cs);
            if (n >= 0) gdn_chunk_min = n;
        }
        gdn_force_recurrent = std::getenv("QWEN4_GDN_RECURRENT") != nullptr;
        icfg.n_heads = cfg.indexer_n_heads;
        icfg.head_dim = cfg.indexer_head_dim;
        icfg.budget = cfg.indexer_budget;
        icfg.compress = cfg.indexer_compress_ratio;
        icfg.rope_dim = cfg.rotary_dim();
        icfg.rope_theta = cfg.rope_theta;
        icfg.eps = cfg.rms_norm_eps;
        qsa_force_dense = std::getenv("QWEN4_QSA_DENSE") != nullptr ||
                          std::getenv("QWEN4_QSA_SPARSE") == nullptr;
        validate();
        if (const char* cs = std::getenv("QWEN4_CUDA_GRAPH_MAX_BATCH")) {
            const int64_t n = std::atoll(cs);
            if (n > 0) {
                graph_rows_ = 1;
                for (int64_t s : kGraphBuckets) {
                    if (s <= n) graph_rows_ = s;
                }
            }
        }
        if (graph_wanted()) {
            const int64_t ple_dim =
                (opts.load_ple && !cfg.ple_layer_ids.empty()) ? cfg.ple_embed_dim : 1;
            graphs_ = std::make_unique<GraphCache>(device, cfg.vocab_size, ple_dim);
        }
    }

    // 本 rank 在某个被切分维度上的 [start, len)。
    int64_t shard_start(int64_t total) const { return tp_rank * (total / tp_world); }
    int64_t shard_len(int64_t total) const { return total / tp_world; }

    // ---- 权重索引校验（不读数据，--inspect 用） ----
    void expect(const std::string& name, const std::vector<int64_t>& shape) {
        const TensorInfo* info = index.find(name);
        if (info == nullptr) {
            problems.push_back("missing: " + name);
            return;
        }
        if (opts.validate_shapes && info->shape != shape) {
            problems.push_back("shape mismatch: " + name + " got " + shape_str(info->shape) +
                               " want " + shape_str(shape));
            return;
        }
        ++index_tensors;
        index_bytes += info->nbytes();
    }

    void validate() {
        const int64_t H = cfg.hidden_size;
        const int64_t HC = cfg.hc_hidden_size();
        const int64_t V = cfg.vocab_size;

        // TP 可切分性检查：切分维度必须能被 tp 整除；QSA 的 KV 头不整除时复制。
        if (tp_world > 1) {
            auto need = [&](const char* what, int64_t total) {
                if (total % tp_world != 0) {
                    problems.push_back(std::string("tp: ") + what + "=" +
                                       std::to_string(total) + " 不能被 TP=" +
                                       std::to_string(tp_world) + " 整除");
                }
            };
            need("vocab_size", V);
            need("num_attention_heads", cfg.num_attention_heads);
            need("linear_num_key_heads", cfg.linear_num_key_heads);
            need("linear_num_value_heads", cfg.linear_num_value_heads);
            need("moe_intermediate_size", cfg.moe_intermediate_size);
            need("shared_expert_intermediate_size", cfg.shared_expert_intermediate_size);
            need("split_ngram_parts", cfg.split_ngram_parts);
            // QSA 局部 GQA 比例：Hq/tp 必须是 max(1, Hk/tp) 的整数倍。
            const int64_t hq_l = cfg.num_attention_heads / tp_world;
            const int64_t hk_l = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
            if (hq_l % hk_l != 0) {
                problems.push_back("tp: QSA 局部头数 Hq=" + std::to_string(hq_l) +
                                   " 不是 Hk=" + std::to_string(hk_l) + " 的整数倍");
            }
            // GDN 局部 GQA 比例：Hv/tp 必须是 Hk/tp 的整数倍。
            const int64_t hv_l = cfg.linear_num_value_heads / tp_world;
            const int64_t hk_gdn_l = cfg.linear_num_key_heads / tp_world;
            if (hk_gdn_l <= 0 || hv_l % hk_gdn_l != 0) {
                problems.push_back("tp: GDN 局部头数 Hv=" + std::to_string(hv_l) +
                                   " 不是 Hk=" + std::to_string(hk_gdn_l) + " 的整数倍");
            }
        }

        expect("model.language_model.embed_tokens.weight", {V, H});
        expect("lm_head.weight", {V, H});
        expect("model.language_model.hyper_connection_mixer.hc_norm.weight", {HC});
        expect("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
               {cfg.hc_lowrank, HC});
        expect("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
               {HC, cfg.hc_lowrank});

        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
                const std::string q = p + hc;
                expect(q + "hc_norm.weight", {HC});
                expect(q + "input_mix_weight_down.weight", {cfg.hc_lowrank, HC});
                expect(q + "input_mix_weight_up.weight", {HC, cfg.hc_lowrank});
                expect(q + "block_inject_weight.weight", {cfg.hc_count, HC});
            }

            // MoE
            expect(p + "mlp.gate.weight", {cfg.num_experts, H});
            expect(p + "mlp.experts.gate_up_proj",
                   {cfg.num_experts, 2 * cfg.moe_intermediate_size, H});
            expect(p + "mlp.experts.down_proj",
                   {cfg.num_experts, H, cfg.moe_intermediate_size});
            expect(p + "mlp.shared_expert.gate_proj.weight",
                   {cfg.shared_expert_intermediate_size, H});
            expect(p + "mlp.shared_expert.up_proj.weight",
                   {cfg.shared_expert_intermediate_size, H});
            expect(p + "mlp.shared_expert.down_proj.weight",
                   {H, cfg.shared_expert_intermediate_size});
            expect(p + "mlp.shared_expert_gate.weight", {1, H});

            if (cfg.is_linear_layer(l)) {
                expect(p + "linear_attn.in_proj_qkv.weight", {cfg.linear_conv_dim(), H});
                expect(p + "linear_attn.in_proj_z.weight", {cfg.linear_value_dim(), H});
                expect(p + "linear_attn.in_proj_b.weight", {cfg.linear_num_value_heads, H});
                expect(p + "linear_attn.in_proj_a.weight", {cfg.linear_num_value_heads, H});
                expect(p + "linear_attn.conv1d.weight",
                       {cfg.linear_conv_dim(), 1, cfg.linear_conv_kernel_dim});
                expect(p + "linear_attn.A_log", {cfg.linear_num_value_heads});
                expect(p + "linear_attn.dt_bias", {cfg.linear_num_value_heads});
                expect(p + "linear_attn.norm.weight", {cfg.linear_value_head_dim});
                expect(p + "linear_attn.out_proj.weight", {H, cfg.linear_value_dim()});
            } else {
                const int64_t qdim = cfg.num_attention_heads * cfg.head_dim;
                const int64_t kvdim = cfg.num_key_value_heads * cfg.head_dim;
                expect(p + "self_attn.q_proj.weight", {2 * qdim, H});
                expect(p + "self_attn.k_proj.weight", {kvdim, H});
                expect(p + "self_attn.v_proj.weight", {kvdim, H});
                expect(p + "self_attn.o_proj.weight", {H, qdim});
                expect(p + "self_attn.q_norm.weight", {cfg.head_dim});
                expect(p + "self_attn.k_norm.weight", {cfg.head_dim});
                expect(p + "self_attn.indexer.index_qk_proj.weight",
                       {(cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, H});
                expect(p + "self_attn.indexer.q_layernorm.weight", {cfg.indexer_head_dim});
                expect(p + "self_attn.indexer.k_layernorm.weight", {cfg.indexer_head_dim});
            }

            if (opts.load_ple && cfg.is_ple_layer(l)) {
                const std::string q = p + "ple.";
                expect(q + "key_proj.weight", {HC, cfg.ple_embed_dim});
                expect(q + "value_proj.weight", {H, cfg.ple_embed_dim});
                expect(q + "norm_key.weight", {HC});
                expect(q + "norm_query.weight", {HC});
                expect(q + "norm_conv.weight", {HC});
                expect(q + "conv1d.weight", {HC, 1, cfg.ple_conv_kernel_size});
                expect(q + "ple_embedding.layer_multipliers", {cfg.ngram_size});
                expect(q + "ple_embedding.ngram_heads_offsets", {cfg.ngram_heads()});
                expect(q + "ple_embedding.ngram_heads_vocab_sizes", {cfg.ngram_heads()});
                for (int64_t s = 0; s < cfg.split_ngram_parts; ++s) {
                    const TensorInfo* info =
                        index.find(q + "ple_embedding.ngram_embedding.shard_" +
                                   std::to_string(s) + ".weight");
                    if (info == nullptr) {
                        problems.push_back("missing: " + q + "ple_embedding.shard_" +
                                           std::to_string(s));
                    } else {
                        ++index_tensors;
                        index_bytes += info->nbytes();
                    }
                }
            }
        }
    }

    // ---- 权重加载 ----
    struct Loader {
        const WeightIndex& index;
        torch::Device device;
        int64_t tp = 1;
        int64_t rank = 0;
        size_t tensors = 0;
        size_t bytes = 0;  // 实际搬到计算设备的字节数（TP 下为分片大小）

        // mmap 上的只读 view，不搬设备、不计账。
        Tensor view(const std::string& name) {
            const TensorInfo* info = index.find(name);
            TORCH_CHECK(info != nullptr, "missing tensor: ", name);
            auto options = torch::TensorOptions().dtype(scalar_type(info->dtype));
            return torch::from_blob(const_cast<void*>(index.data(*info)), info->shape, options);
        }

        // 计账 + 可选 (1+w) + 搬设备。
        Tensor finish(Tensor t, bool plus_one) {
            ++tensors;
            bytes += static_cast<size_t>(t.numel()) * t.element_size();
            if (plus_one) t = t.to(torch::kFloat32) + 1.0;
            if (device.is_cuda()) t = t.to(device);
            return t;
        }

        // 常驻主机内存（PLE n-gram 表分片）。
        Tensor load_cpu(const std::string& name) {
            Tensor t = view(name);
            ++tensors;
            bytes += static_cast<size_t>(t.numel()) * t.element_size();
            return t;
        }

        // plus_one: Qwen4MoeTextRMSNorm 的 (1 + w) 约定，转 fp32 保存。
        Tensor load(const std::string& name, bool plus_one = false) {
            return finish(view(name), plus_one);
        }

        // 沿 dim 取 [start, start+len) 切片；tp==1 时 start/len 覆盖整维，narrow 是零拷贝 view。
        Tensor load_part(const std::string& name, int64_t dim, int64_t start, int64_t len,
                         bool plus_one = false) {
            Tensor t = view(name).narrow(dim, start, len);
            if (tp > 1) t = t.contiguous();
            return finish(t, plus_one);
        }

        // 按第 0 维（输出维）切分。
        Tensor load_rows(const std::string& name, bool plus_one = false) {
            Tensor t = view(name);
            const int64_t total = t.size(0);
            TORCH_CHECK(total % tp == 0, name, ": 输出维 ", total, " 不能被 TP=", tp, " 整除");
            return load_part(name, 0, rank * (total / tp), total / tp, plus_one);
        }

        // 按第 1 维（输入维）切分。
        Tensor load_cols(const std::string& name, bool plus_one = false) {
            Tensor t = view(name);
            const int64_t total = t.size(1);
            TORCH_CHECK(total % tp == 0, name, ": 输入维 ", total, " 不能被 TP=", tp, " 整除");
            return load_part(name, 1, rank * (total / tp), total / tp, plus_one);
        }
    };

    HcWeights load_hc(Loader& L, const std::string& p, bool with_inject) {
        HcWeights hc;
        hc.norm = L.load(p + "hc_norm.weight", /*plus_one=*/true);
        hc.down = L.load(p + "input_mix_weight_down.weight");
        hc.up = L.load(p + "input_mix_weight_up.weight");
        if (with_inject) hc.inject = L.load(p + "block_inject_weight.weight");
        return hc;
    }

    void load_layer(Loader& L, int64_t l, LayerWeights& lw) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        lw.attn_hc = load_hc(L, p + "attn_hyper_connection.", true);
        lw.mlp_hc = load_hc(L, p + "mlp_hyper_connection.", true);

        // MoE：router 与 shared_expert_gate 复制；专家按 TP 切中间维
        // （gate_up 切输出维、down 切输入维），输出 all-reduce。
        // 注意 gate_up_proj 的输出是 [gate(inter) | up(inter)] 两段，
        // 必须分别切再拼接，不能直接按 2*inter 切（否则某 rank 只拿到 gate 或 up）。
        const int64_t inter_l = cfg.moe_intermediate_size / tp_world;
        const int64_t shared_l = cfg.shared_expert_intermediate_size / tp_world;
        lw.moe_gate = L.load(p + "mlp.gate.weight");
        {
            const std::string name = p + "mlp.experts.gate_up_proj";
            const int64_t off = shard_start(cfg.moe_intermediate_size);
            auto g = L.load_part(name, /*dim=*/1, off, inter_l);
            auto u = L.load_part(name, /*dim=*/1, cfg.moe_intermediate_size + off, inter_l);
            lw.experts_gate_up = torch::cat({g, u}, /*dim=*/1);
        }
        lw.experts_down = L.load_part(p + "mlp.experts.down_proj", /*dim=*/2,
                                      shard_start(cfg.moe_intermediate_size), inter_l);
        lw.shared_gate = L.load_part(p + "mlp.shared_expert.gate_proj.weight", /*dim=*/0,
                                     shard_start(cfg.shared_expert_intermediate_size), shared_l);
        lw.shared_up = L.load_part(p + "mlp.shared_expert.up_proj.weight", /*dim=*/0,
                                   shard_start(cfg.shared_expert_intermediate_size), shared_l);
        lw.shared_down = L.load_part(p + "mlp.shared_expert.down_proj.weight", /*dim=*/1,
                                     shard_start(cfg.shared_expert_intermediate_size), shared_l);
        lw.shared_expert_gate = L.load(p + "mlp.shared_expert_gate.weight");

        lw.is_linear = cfg.is_linear_layer(l);
        if (lw.is_linear) {
            // GDN：Q/K 头 16、V 头 32，TP=8 时每卡 2 个 QK 头 + 4 个 V 头。
            // in_proj_qkv 的输出是 [Q | K | V] 三段，需要分别切再拼接。
            const int64_t Hk = cfg.linear_num_key_heads;
            const int64_t Hv = cfg.linear_num_value_heads;
            const int64_t Dk = cfg.linear_key_head_dim;
            const int64_t Dv = cfg.linear_value_head_dim;
            const int64_t qk_l = (Hk / tp_world) * Dk;
            const int64_t v_l = (Hv / tp_world) * Dv;
            const int64_t qk_off = shard_start(Hk * Dk);
            const int64_t v_off = shard_start(Hv * Dv);
            auto cat3 = [&](const std::string& name, int64_t dim) {
                auto q = L.load_part(name, dim, qk_off, qk_l);
                auto k = L.load_part(name, dim, Hk * Dk + qk_off, qk_l);
                auto v = L.load_part(name, dim, 2 * Hk * Dk + v_off, v_l);
                return torch::cat({q, k, v}, dim);
            };
            lw.in_proj_qkv = cat3(p + "linear_attn.in_proj_qkv.weight", /*dim=*/0);
            lw.conv1d = cat3(p + "linear_attn.conv1d.weight", /*dim=*/0);
            lw.in_proj_z = L.load_part(p + "linear_attn.in_proj_z.weight", /*dim=*/0, v_off, v_l);
            lw.in_proj_b = L.load_part(p + "linear_attn.in_proj_b.weight", /*dim=*/0,
                                       shard_start(Hv), Hv / tp_world);
            lw.in_proj_a = L.load_part(p + "linear_attn.in_proj_a.weight", /*dim=*/0,
                                       shard_start(Hv), Hv / tp_world);
            lw.A_log = L.load_part(p + "linear_attn.A_log", /*dim=*/0, shard_start(Hv),
                                   Hv / tp_world);
            lw.dt_bias = L.load_part(p + "linear_attn.dt_bias", /*dim=*/0, shard_start(Hv),
                                     Hv / tp_world);
            lw.gdn_norm = L.load(p + "linear_attn.norm.weight");  // 按 head_dim 归一化，复制
            lw.out_proj = L.load_part(p + "linear_attn.out_proj.weight", /*dim=*/1, v_off, v_l);
            // rowwise 层：TP=1 与 TP>1 都保持 bf16 权重，走同一条数值路径。
            // 分片部分和在 all_reduce_sum 内部用 fp32 累加，再转回 bf16。
        } else {
            // QSA：Q 头 16 可切；KV 头 2 不整除 TP=8，整份复制，前向只取本 rank 需要的头。
            const int64_t Hq = cfg.num_attention_heads;
            const int64_t D = cfg.head_dim;
            const int64_t qdim_l = (Hq / tp_world) * D;
            lw.q_proj = L.load_part(p + "self_attn.q_proj.weight", /*dim=*/0,
                                    shard_start(2 * Hq * D), 2 * qdim_l);
            lw.k_proj = L.load(p + "self_attn.k_proj.weight");
            lw.v_proj = L.load(p + "self_attn.v_proj.weight");
            lw.o_proj = L.load_part(p + "self_attn.o_proj.weight", /*dim=*/1,
                                    shard_start(Hq * D), qdim_l);
            lw.q_norm = L.load(p + "self_attn.q_norm.weight", /*plus_one=*/true);
            lw.k_norm = L.load(p + "self_attn.k_norm.weight", /*plus_one=*/true);
            lw.indexer_qk = L.load(p + "self_attn.indexer.index_qk_proj.weight");
            lw.indexer_q_norm = L.load(p + "self_attn.indexer.q_layernorm.weight", true);
            lw.indexer_k_norm = L.load(p + "self_attn.indexer.k_layernorm.weight", true);
        }

        if (opts.load_ple && cfg.is_ple_layer(l)) {
            lw.has_ple = true;
            ple_layer = l;
            const std::string q = p + "ple.";
            // PLE 投影层很小（~40MB），整份复制；只有 40GB 的 n-gram 表按行切分。
            lw.ple_key_proj = L.load(q + "key_proj.weight");
            lw.ple_value_proj = L.load(q + "value_proj.weight");
            lw.ple_norm_key = L.load(q + "norm_key.weight", true);
            lw.ple_norm_query = L.load(q + "norm_query.weight", true);
            lw.ple_norm_conv = L.load(q + "norm_conv.weight", true);
            lw.ple_conv1d = L.load(q + "conv1d.weight");
            const int64_t parts = cfg.split_ngram_parts;
            const int64_t parts_l = parts / tp_world;
            const int64_t first = tp_rank * parts_l;
            lw.ple_shards.reserve(static_cast<size_t>(parts_l));
            for (int64_t s = first; s < first + parts_l; ++s) {
                lw.ple_shards.push_back(L.load_cpu(
                    q + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight"));
            }
        }
    }

    void load_ple_meta(Loader& L) {
        if (ple_layer < 0) return;
        const std::string q =
            "model.language_model.layers." + std::to_string(ple_layer) + ".ple.";
        ple.ngram_size = cfg.ngram_size;
        ple.heads_per_ngram = cfg.heads_per_ngram;
        ple.ngram_heads = cfg.ngram_heads();
        ple.head_dim = cfg.ngram_head_dim();
        ple.eos = eos_token_id;
        ple.mult = to_int64_vec(L.load_cpu(q + "ple_embedding.layer_multipliers"));
        ple.offsets = to_int64_vec(L.load_cpu(q + "ple_embedding.ngram_heads_offsets"));
        ple.vocab_sizes = to_int64_vec(L.load_cpu(q + "ple_embedding.ngram_heads_vocab_sizes"));
        ple.rows_per_shard = w.layers[static_cast<size_t>(ple_layer)].ple_shards[0].size(0);
        ple.total_rows = cfg.split_ngram_parts * ple.rows_per_shard;
        ple.rows_local = ple.total_rows / tp_world;
        ple.row_base = tp_rank * ple.rows_local;
        TORCH_CHECK(static_cast<int64_t>(ple.mult.size()) == ple.ngram_size,
                    "PLE layer_multipliers 长度不符");
        TORCH_CHECK(static_cast<int64_t>(ple.offsets.size()) == ple.ngram_heads,
                    "PLE ngram_heads_offsets 长度不符");
        TORCH_CHECK(static_cast<int64_t>(ple.vocab_sizes.size()) == ple.ngram_heads,
                    "PLE ngram_heads_vocab_sizes 长度不符");
    }

    void load_weights() {
        if (loaded) return;
        const auto t0 = std::chrono::steady_clock::now();
        Loader L{index, device, tp_world, tp_rank};

        // 词表并行：embed / lm_head 按词表维切分，前向 gather 后 all-reduce / all-gather。
        const int64_t V = cfg.vocab_size;
        w.embed = L.load_part("model.language_model.embed_tokens.weight", /*dim=*/0,
                              shard_start(V), shard_len(V));
        w.lm_head = L.load_part("lm_head.weight", /*dim=*/0, shard_start(V), shard_len(V));
        w.mixer = load_hc(L, "model.language_model.hyper_connection_mixer.", false);
        // mixer 没有 block_inject_weight；ops::hyper_connection 需要占位，用零张量。
        w.mixer.inject = torch::zeros(
            {cfg.hc_count, cfg.hc_hidden_size()},
            torch::TensorOptions().dtype(torch::kBFloat16).device(device));

        w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            load_layer(L, l, w.layers[static_cast<size_t>(l)]);
        }
        load_ple_meta(L);

        load_tensors = L.tensors;
        load_bytes = L.bytes;
        load_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        loaded = true;
    }

    // ---- PLE n-gram id ----
    // 复刻 reference 的 _shift_right_ignore_eos + layer_multipliers 哈希。
    //   ids:       本块（或整段）的 T 个 token
    //   prev:      ids 之前的 ngram_size-1 个 token（序列开头之前用 eos 填充）
    //   since_eos: ids[0] 距上一个 eos 的 token 数，即它在段内的下标（见下）
    // 返回 [1, T, ngram_heads] int64（CPU）。整段 prefill 传 prev 全 eos、since_eos=0，
    // 与只按 ids 计算的原始实现逐位一致；分块 prefill 传 DecodeState 里的上文。
    Tensor compute_ngram_ids(const std::vector<int64_t>& ids, const std::vector<int64_t>& prev,
                             int64_t since_eos) const {
        const int64_t T = static_cast<int64_t>(ids.size());
        const int64_t ns = ple.ngram_size, ctx = ns - 1;
        TORCH_CHECK(static_cast<int64_t>(prev.size()) == ctx,
                    "compute_ngram_ids: 上文应为 ", ctx, " 个 token");
        // hist[ctx + t] = ids[t]，hist[0..ctx) = prev：下标即「块首为 ctx」的位置。
        const int64_t L = ctx + T;
        std::vector<int64_t> hist(static_cast<size_t>(L));
        for (int64_t i = 0; i < ctx; ++i) hist[static_cast<size_t>(i)] = prev[static_cast<size_t>(i)];
        for (int64_t i = 0; i < T; ++i) hist[static_cast<size_t>(ctx + i)] = ids[static_cast<size_t>(i)];

        // pos_in_seg[t]：token t 距段首（上一个 eos 之后）的下标 = t - (上一个 eos 的下标 + 1)。
        // 块首由 since_eos 延续；块内上一个 token 是 eos 则从 0 重新计数。
        std::vector<int64_t> pos_in_seg(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) {
            pos_in_seg[static_cast<size_t>(t)] =
                (t == 0) ? since_eos
                         : (ids[static_cast<size_t>(t - 1)] == ple.eos)
                               ? 0
                               : pos_in_seg[static_cast<size_t>(t - 1)] + 1;
        }

        // shifted[s][t]：右移 s 位，越出段首的部分用 eos 填充
        std::vector<std::vector<int64_t>> shifted(
            static_cast<size_t>(ns), std::vector<int64_t>(static_cast<size_t>(T)));
        for (int64_t s = 0; s < ns; ++s) {
            for (int64_t t = 0; t < T; ++t) {
                const int64_t src = ctx + t - s;  // >= 0：s <= ctx
                shifted[static_cast<size_t>(s)][static_cast<size_t>(t)] =
                    (pos_in_seg[static_cast<size_t>(t)] >= s) ? hist[static_cast<size_t>(src)]
                                                             : ple.eos;
            }
        }

        const int64_t orders = ple.ngram_size - 1;
        std::vector<int64_t> out(static_cast<size_t>(T * ple.ngram_heads));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t o = 0; o < orders; ++o) {
                const int64_t n = o + 2;
                uint64_t mixed = static_cast<uint64_t>(shifted[0][static_cast<size_t>(t)]) *
                                 static_cast<uint64_t>(ple.mult[0]);
                for (int64_t pos = 1; pos < n; ++pos) {
                    mixed ^= static_cast<uint64_t>(shifted[static_cast<size_t>(pos)][static_cast<size_t>(t)]) *
                             static_cast<uint64_t>(ple.mult[static_cast<size_t>(pos)]);
                }
                const int64_t v = static_cast<int64_t>(mixed);
                for (int64_t j = 0; j < ple.heads_per_ngram; ++j) {
                    const int64_t h = o * ple.heads_per_ngram + j;
                    const int64_t p = ple.vocab_sizes[static_cast<size_t>(h)];
                    int64_t r = v % p;
                    if (r < 0) r += p;
                    out[static_cast<size_t>(t * ple.ngram_heads + h)] =
                        r + ple.offsets[static_cast<size_t>(h)];
                }
            }
        }
        return torch::from_blob(out.data(), {1, T, ple.ngram_heads},
                                torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    }

    // 整段（从序列开头算起）的 n-gram id：上文全是 eos 填充。
    Tensor compute_ngram_ids(const std::vector<int64_t>& ids) const {
        return compute_ngram_ids(
            ids, std::vector<int64_t>(static_cast<size_t>(ple.ngram_size - 1), ple.eos), 0);
    }

    // 分块 prefill 一块的 n-gram id：上文取 st.ids 的最后 ngram_size-1 个（序列开头之前
    // 仍是 eos 填充），块首的段内下标取 st.since_eos。
    Tensor compute_ngram_ids_chunk(const DecodeState& st, const std::vector<int64_t>& ids) const {
        const int64_t ctx = ple.ngram_size - 1;
        std::vector<int64_t> prev(static_cast<size_t>(ctx), ple.eos);
        for (int64_t i = 0; i < ctx; ++i) {
            const int64_t g = static_cast<int64_t>(st.ids.size()) - ctx + i;
            if (g >= 0) prev[static_cast<size_t>(i)] = st.ids[static_cast<size_t>(g)];
        }
        return compute_ngram_ids(ids, prev, st.since_eos);
    }

    // decode 时只算最后一个位置的 n-gram id（O(1)，不扫全序列），写入 out[ngram_heads]。
    // since_eos 是「当前 token 之前、距上一个 eos 的 token 数」，与
    // compute_ngram_ids 里 pos_in_seg 的定义一致。
    void ngram_ids_last(const std::vector<int64_t>& ids, int64_t since_eos, int64_t* out) const {
        const int64_t t = static_cast<int64_t>(ids.size()) - 1;
        const int64_t orders = ple.ngram_size - 1;
        for (int64_t o = 0; o < orders; ++o) {
            const int64_t n = o + 2;
            uint64_t mixed = 0;
            for (int64_t pos = 0; pos < n; ++pos) {
                const int64_t v = (since_eos >= pos && t - pos >= 0)
                                      ? ids[static_cast<size_t>(t - pos)]
                                      : ple.eos;
                if (pos == 0) {
                    mixed = static_cast<uint64_t>(v) * static_cast<uint64_t>(ple.mult[0]);
                } else {
                    mixed ^= static_cast<uint64_t>(v) *
                             static_cast<uint64_t>(ple.mult[static_cast<size_t>(pos)]);
                }
            }
            const int64_t vv = static_cast<int64_t>(mixed);
            for (int64_t j = 0; j < ple.heads_per_ngram; ++j) {
                const int64_t h = o * ple.heads_per_ngram + j;
                const int64_t p = ple.vocab_sizes[static_cast<size_t>(h)];
                int64_t r = vv % p;
                if (r < 0) r += p;
                out[static_cast<size_t>(h)] = r + ple.offsets[static_cast<size_t>(h)];
            }
        }
    }

    Tensor compute_ngram_ids_last(const std::vector<int64_t>& ids, int64_t since_eos) const {
        std::vector<int64_t> out(static_cast<size_t>(ple.ngram_heads));
        ngram_ids_last(ids, since_eos, out.data());
        return torch::from_blob(out.data(), {1, 1, ple.ngram_heads},
                                torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    }

    // 批处理 decode 的 PLE n-gram id：每个序列只算最后一个位置，拼成 [B, 1, ngram_heads]。
    Tensor ngram_ids_last_batch(const std::vector<DecodeState*>& sts) {
        const int64_t B = static_cast<int64_t>(sts.size());
        std::vector<int64_t> out(static_cast<size_t>(B * ple.ngram_heads));
        for (int64_t b = 0; b < B; ++b) {
            ngram_ids_last(sts[static_cast<size_t>(b)]->ids, sts[static_cast<size_t>(b)]->since_eos,
                           out.data() + b * ple.ngram_heads);
        }
        return torch::from_blob(out.data(), {B, 1, ple.ngram_heads},
                                torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    }

    // PLE n-gram 表的行 gather（主机侧）：ids[k] 对应的 [head_dim] 行写到 out + k*stride，
    // 越界 id（TP 下属于其他 rank 的行区间）保持 out 里的原值（调用方已清零）。与
    // ops::ple_embedding_gather 逐位一致，但只做 n 次按行 memcpy，不扫 128 个分片。
    void ple_gather_rows(const int64_t* ids, int64_t n, const LayerWeights& lw, char* out,
                         int64_t stride) const {
        const int64_t D = lw.ple_shards[0].size(-1);
        const int64_t rps = ple.rows_per_shard, nshards = static_cast<int64_t>(lw.ple_shards.size());
        const size_t esz = lw.ple_shards[0].element_size();
        const size_t bytes = static_cast<size_t>(D) * esz;
        for (int64_t k = 0; k < n; ++k) {
            const int64_t id = ids[k];
            const int64_t shard = id >= 0 ? id / rps : -1;
            if (shard < 0 || shard >= nshards) continue;
            const Tensor& t = lw.ple_shards[static_cast<size_t>(shard)];
            const int64_t row = id - shard * rps;
            std::memcpy(out + static_cast<ptrdiff_t>(k) * stride,
                        static_cast<const char*>(t.data_ptr()) +
                            static_cast<ptrdiff_t>(row) * t.stride(0) * static_cast<ptrdiff_t>(esz),
                        bytes);
        }
    }

    // local_ids: [..., ngram_heads] int64（主机）-> [..., ngram_heads*head_dim]（分片 dtype，主机）。
    Tensor ple_gather_cpu(const Tensor& local_ids, const LayerWeights& lw) const {
        const int64_t H = local_ids.size(-1), D = lw.ple_shards[0].size(-1);
        auto flat = local_ids.to(torch::kLong).contiguous().reshape({-1});
        const int64_t N = flat.numel();
        auto out = torch::zeros({N, D}, lw.ple_shards[0].options());
        ple_gather_rows(flat.data_ptr<int64_t>(), N, lw, static_cast<char*>(out.data_ptr()),
                        static_cast<int64_t>(D * lw.ple_shards[0].element_size()));
        auto sizes = local_ids.sizes().vec();
        sizes.back() = H * D;
        return out.reshape(sizes);
    }

    // PLE 层的 n-gram 嵌入：ids [..., ngram_heads] int64（主机）-> 计算设备上的
    // [..., ngram_heads*head_dim] bf16。n-gram 表常驻主机，gather 只能发生在 CPU，
    // 所以 CUDA Graph 把这一步的结果当作静态输入（见 fill_graph_inputs）。
    Tensor ple_embed(const Tensor& nids) const {
        debug_dump_i64("ngram_ids", nids);
        return ple_gather_cpu(nids - ple.row_base, w.layers[static_cast<size_t>(ple_layer)])
            .to(device);
    }

    // ---- PLE 前向 ----
    // emb: [B, T, ngram_heads*head_dim] bf16（计算设备上），由 ple_embed 在主机上 gather
    // 后搬来（整段 prefill 用 compute_ngram_ids，分块 prefill 用 compute_ngram_ids_chunk，
    // decode 用 compute_ngram_ids_last；CUDA Graph 模式下是 replay 前填好的静态输入）。
    // step=false 时 seq_offset 是状态里已有的 token 数：0 = 从空状态整段（零左填充），
    // >0 = 分块 prefill 的一块（用 s.ple_conv 左填充，块后写回）。
    Tensor ple_forward(const LayerWeights& lw, const Tensor& h, Tensor emb,
                       const StateRef& s, bool step, int64_t seq_offset) {
        const int64_t B = h.size(0), T = h.size(1);
        const int64_t hidden = cfg.hidden_size, hc = cfg.hc_count;
        // TP：n-gram 表按全局行区间切分，本 rank 只 gather 自己那 1/tp 行；
        // 越界 id 在 ple_gather_rows 里保持为零，all-reduce 后得到完整嵌入。
        tp.all_reduce_sum(emb);

        auto key = ops::rms_norm_grouped(linear_fwd(emb, lw.ple_key_proj), lw.ple_norm_key,
                                         hidden, cfg.rms_norm_eps);
        auto value = linear_fwd(emb, lw.ple_value_proj);  // [1, T, hidden]
        auto nq = ops::rms_norm_grouped(h, lw.ple_norm_query, hidden, cfg.rms_norm_eps);

        auto keyv = key.reshape({B, T, hc, hidden});
        auto nqv = nq.reshape({B, T, hc, hidden});
        auto gate = (keyv * nqv).sum(/*dim=*/-1, /*keepdim=*/true) /
                    std::sqrt(static_cast<double>(hidden));
        // reference 的 signed-sqrt 变换
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign();
        auto gated = torch::sigmoid(gate) * value.unsqueeze(-2);  // [B, T, hc, hidden]
        auto gated_flat = gated.reshape({B, T, hc * hidden});
        auto gated_normed =
            ops::rms_norm_grouped(gated_flat, lw.ple_norm_conv, hidden, cfg.rms_norm_eps);
        Tensor conv_out;
        if (step) {
            TORCH_CHECK(T == 1, "ple_forward: step 需要 T=1");
            conv_out = causal_conv1d_step(gated_normed, *s.ple_conv, lw.ple_conv1d,
                                          cfg.ngram_size, /*silu=*/true);
        } else if (seq_offset == 0) {
            conv_out = causal_conv1d(gated_normed, lw.ple_conv1d, cfg.ngram_size, /*silu=*/true);
            s.ple_conv->copy_(conv_state_from(gated_normed, cfg.ngram_size,
                                               cfg.ple_conv_kernel_size));
        } else {
            conv_out = causal_conv1d_cont(gated_normed, *s.ple_conv, lw.ple_conv1d, cfg.ngram_size,
                                          /*silu=*/true);
        }
        debug_dump("ple_emb", emb);
        debug_dump("ple_gated", gated_flat);
        debug_dump("ple_conv", conv_out);
        return gated_flat + conv_out;
    }

    // ---- Gated DeltaNet ----
    // conv 之后的部分：q/k/v 拆分 + 递推 + 输出门 + out_proj。
    // state 是 [B, Hv, Dk, Dv] fp32，原地更新为最后位置的状态。
    Tensor gdn_after_conv(const LayerWeights& lw, const Tensor& qkv, const Tensor& z,
                          const Tensor& b, const Tensor& a, Tensor& state, bool timing) {
        const int64_t B = qkv.size(0), T = qkv.size(1);
        const int64_t Hk = cfg.linear_num_key_heads / tp_world;
        const int64_t Hv = cfg.linear_num_value_heads / tp_world;
        const int64_t Dk = cfg.linear_key_head_dim, Dv = cfg.linear_value_head_dim;
        auto q = qkv.narrow(-1, 0, Hk * Dk).reshape({B, T, Hk, Dk});
        auto k = qkv.narrow(-1, Hk * Dk, Hk * Dk).reshape({B, T, Hk, Dk});
        auto v = qkv.narrow(-1, 2 * Hk * Dk, Hv * Dv).reshape({B, T, Hv, Dv});
        auto g = -torch::exp(lw.A_log.to(torch::kFloat32)) *
                 torch::softplus(a.to(torch::kFloat32) + lw.dt_bias.to(torch::kFloat32));
        // T=1（decode）走逐 token 递推；足够长的 prefill 走分块 UT 变换，两者数学等价。
        const auto t = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ops::DeltaNetResult res =
            (T >= gdn_chunk_min && !gdn_force_recurrent)
                ? ops::chunk_gated_delta_rule(q, k, v, g, b, state, gdn_chunk)
                : ops::gated_deltanet_recurrent(q, k, v, g, b, state);
        if (timing) {
            c10::cuda::device_synchronize();
            std::fprintf(stderr, "[profile]       delta-rule %.2f ms\n",
                         ms_between(t, std::chrono::steady_clock::now()));
        }
        state.copy_(res.state);  // 原地写回，保持 BatchState 行视图有效
        // 补偿 reference 的 q /= sqrt(Dk)（q 只影响输出，不影响状态）。
        auto o = (res.o.to(torch::kFloat32) * (1.0 / std::sqrt(static_cast<double>(Dk))))
                     .to(qkv.scalar_type());
        // GDN 的输出门是 sigmoid（config.output_gate_type="sigmoid"），不是 silu；
        // ops::rms_norm_gated 固定用 silu，这里用 rms_norm + sigmoid 组合。
        auto normed = ops::rms_norm(o, lw.gdn_norm, cfg.rms_norm_eps);
        o = (normed.to(torch::kFloat32) * torch::sigmoid(z.to(torch::kFloat32)))
                .to(qkv.scalar_type());
        // out_proj 是 rowwise（按输入维切分），输出是部分和，all-reduce 后各 rank 一致。
        auto out = linear_fwd_out(o.reshape({B, T, Hv * Dv}), lw.out_proj);
        tp.all_reduce_sum(out);
        return out.to(qkv.scalar_type());
    }

    // step=false：整段 prefill（全量 conv）；step=true：单 token 增量（conv 历史）。
    // recurrent state 与 conv 历史在 s 上原地更新。
    // step=false 时 seq_offset 是状态里已有的 token 数：0 = 从空状态整段（零左填充），
    // >0 = 分块 prefill 的一块（用 s.gdn_conv 左填充；recurrent state 本来就以它为初值）。
    Tensor gdn_forward(const LayerWeights& lw, const Tensor& x, const StateRef& s, int64_t li,
                       bool step, int64_t seq_offset) {
        const int64_t B = x.size(0), T = x.size(1);
        const int64_t Hv = cfg.linear_num_value_heads / tp_world;
        const int64_t Dv = cfg.linear_value_head_dim;
        const int64_t K = cfg.linear_conv_kernel_dim;
        auto qkv_pre = linear_fwd(x, lw.in_proj_qkv);
        auto z = linear_fwd(x, lw.in_proj_z).reshape({B, T, Hv, Dv});
        auto b = torch::sigmoid(linear_fwd(x, lw.in_proj_b));  // [B, T, Hv]
        auto a = linear_fwd(x, lw.in_proj_a);                  // [B, T, Hv]
        const bool timing = profile_layers() && device.is_cuda();
        auto sync_ms = [&](std::chrono::steady_clock::time_point& t, const char* what) {
            if (!timing) return;
            c10::cuda::device_synchronize();
            const auto now = std::chrono::steady_clock::now();
            std::fprintf(stderr, "[profile]     gdn %-5s %.2f ms\n", what, ms_between(t, now));
            t = now;
        };
        auto t = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        sync_ms(t, "proj");
        Tensor qkv;
        if (step) {
            TORCH_CHECK(T == 1, "gdn_forward: step 需要 T=1");
            qkv = causal_conv1d_step(qkv_pre, (*s.gdn_conv)[static_cast<size_t>(li)],
                                     lw.conv1d, /*dilation=*/1, /*silu=*/true);
        } else if (seq_offset == 0) {
            qkv = causal_conv1d(qkv_pre, lw.conv1d, /*dilation=*/1, /*silu=*/true);
            (*s.gdn_conv)[static_cast<size_t>(li)].copy_(conv_state_from(qkv_pre, 1, K));
        } else {
            qkv = causal_conv1d_cont(qkv_pre, (*s.gdn_conv)[static_cast<size_t>(li)], lw.conv1d,
                                     /*dilation=*/1, /*silu=*/true);
        }
        sync_ms(t, "conv");
        auto out = gdn_after_conv(lw, qkv, z, b, a, (*s.gdn_state)[static_cast<size_t>(li)], timing);
        sync_ms(t, "delta");  // delta-rule + 输出门 + out_proj
        return out;
    }

    // ---- QSA ----
    // step=false：prefill，调用方已保证 KV 容量 >= seq_offset + T。seq_offset=0 是整段
    // prefill（K/V 写到 [0,T)，全因果）；seq_offset>0 是分块 prefill 的一块（K/V 追加到
    // [seq_offset, seq_offset+T)，本块 query 看得见 cache[:seq_offset+T]，因果只在块内）。
    // step=true：B 个序列各追加 1 个 KV（按各自 position 写入）。
    // 稀疏路径（见 qsa_indexer.hpp）：step 时 KV 长度（图模式按容量）> indexer_budget，
    // prefill 时 seq_offset + T > indexer_budget，由 indexer 选出 budget 个 token + 尾部，
    // 只对这些 K/V 做注意力；否则走下面的全因果路径（T <= budget 时二者等价）。
    Tensor qsa_forward(const LayerWeights& lw, const Tensor& x, const Tensor& positions,
                       const StateRef& s, int64_t li, bool step, int64_t kv_len,
                       bool attn_full_capacity, int64_t seq_offset) {
        const int64_t B = x.size(0), T = x.size(1);
        const int64_t Hq = cfg.num_attention_heads / tp_world;
        const int64_t Hk = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
        const int64_t D = cfg.head_dim;
        // 全局 q 头 -> kv 头的映射：每 (Hq/Hk) 个 q 头共享一个 kv 头。
        const int64_t kv_head_start =
            (tp_rank * Hq) / (cfg.num_attention_heads / cfg.num_key_value_heads);

        auto qg = linear_fwd(x, lw.q_proj).view({B, T, Hq, 2, D});
        auto q = qg.select(3, 0).contiguous();     // [B, T, Hq, D]
        auto gate = qg.select(3, 1).contiguous();  // [B, T, Hq, D]
        q = ops::rms_norm(q, lw.q_norm, cfg.rms_norm_eps);
        // KV 头整份复制在每张卡上，这里只取本 rank 需要的 Hk 个头。
        auto k_w = lw.k_proj.narrow(0, kv_head_start * D, Hk * D);
        auto v_w = lw.v_proj.narrow(0, kv_head_start * D, Hk * D);
        auto k = ops::rms_norm(linear_fwd(x, k_w).view({B, T, Hk, D}), lw.k_norm,
                               cfg.rms_norm_eps);
        auto v = linear_fwd(x, v_w).view({B, T, Hk, D});

        q = q.transpose(1, 2);  // [B, Hq, T, D]
        k = k.transpose(1, 2);  // [B, Hk, T, D]
        v = v.transpose(1, 2);
        apply_rope(q, k, cfg.rotary_dim(), cfg.rope_theta, positions);

        Tensor o;
        auto& kc = (*s.qsa_k)[static_cast<size_t>(li)];
        auto& vc = (*s.qsa_v)[static_cast<size_t>(li)];
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        if (step) {
            // 序列 b 的 K/V 写到 (b, :, position_b, :)：一次 scatter 覆盖全部 B 行。
            TORCH_CHECK(T == 1, "qsa_forward: step 需要 T=1");
            TORCH_CHECK(kv_len <= kc.size(2), "qsa_forward: KV 容量不足（需在调用前扩容）");
            auto idx = positions.reshape({B, 1, 1, 1}).expand({B, Hk, 1, D}).contiguous();
            kc.scatter_(/*dim=*/2, idx, k);
            vc.scatter_(/*dim=*/2, idx, v);
            // 批处理 decode（eager 与 CUDA Graph）传 attn_full_capacity=true：对全容量 K/V 做 mask
            // 注意力（key_pos <= positions[b]）。kv_len 是主机整数，不能进 capture，图模式必须按
            // 全容量算；eager 批路径也走同一条，使 QWEN4_CUDA_GRAPH=0/1 的结果逐位一致（math
            // backend 的 softmax 归约长度不同会差 1 个 bf16 ulp），A/B 只差 launch 开销。
            // 单序列 step() 保持原样：按 kv_len narrow、不加 mask。
            // 稀疏路径同理：图模式按容量决定是否稀疏（图按容量桶捕获，扩容后重捕）。
            const bool sparse =
                !qsa_force_dense && (attn_full_capacity ? kc.size(2) : kv_len) > icfg.budget;
            if (sparse) {
                auto tq = qsa_t0();
                const int64_t n_blocks = (attn_full_capacity ? kc.size(2) : kv_len) / icfg.compress;
                auto sidx = qsa_indexer_select(lw, x, positions, s, li, positions.view({B}),
                                               n_blocks, -1,
                                               attn_full_capacity ? "step" : "p" + std::to_string(kv_len - 1));
                qsa_mark("indexer", tq);
                o = qsa::sparse_attention_decode(q, kc, vc, sidx, scale);
                qsa_mark("attn", tq);
            } else {
                const int64_t attn_len = attn_full_capacity ? kc.size(2) : kv_len;
                o = qsa_attention_decode(q, kc, vc, positions, attn_len, scale,
                                         /*mask_always=*/attn_full_capacity,
                                         /*allow_same_pos=*/graphs_ == nullptr && step_same_pos);
            }
        } else {
            TORCH_CHECK(seq_offset + T <= kc.size(2), "qsa_forward: KV 容量不足（需在调用前扩容）");
            kc.narrow(2, seq_offset, T).copy_(k);
            vc.narrow(2, seq_offset, T).copy_(v);
            if (!qsa_force_dense && seq_offset + T > icfg.budget) {
                auto tq = qsa_t0();
                auto i64 = torch::TensorOptions().dtype(torch::kLong).device(x.device());
                auto seq_lens = torch::full({B}, seq_offset, i64);
                auto sidx = qsa_indexer_select(lw, x, positions, s, li, seq_lens,
                                               (seq_offset + T) / icfg.compress, seq_offset,
                                               "p" + std::to_string(seq_offset));
                qsa_mark("indexer", tq);
                // 完整块数向下取整：容量不是 compress 的整数倍时，末尾不满一块的不算。
                o = qsa::sparse_attention_prefill(q, kc, vc, sidx, scale, icfg.compress,
                                                  kc.size(2) / icfg.compress);
                qsa_mark("attn", tq);
            } else if (seq_offset == 0) {
                o = qsa_attention_chunked(q, k, v, scale, kQsaChunkSize);
            } else if (T == 1) {
                // 单 token 的块就是 decode：走与 step() 相同的无 mask flash 路径，逐位一致。
                o = qsa_attention_decode(q, kc, vc, positions, seq_offset + 1, scale,
                                         /*mask_always=*/false, /*allow_same_pos=*/false);
            } else {
                o = qsa_attention_cont(q, kc, vc, seq_offset, scale);
            }
        }
        o = o * torch::sigmoid(gate.transpose(1, 2));
        o = o.transpose(1, 2).reshape({B, T, Hq * D});
        // o_proj 是 rowwise，输出部分和 all-reduce。
        auto out = linear_fwd_out(o, lw.o_proj);
        tp.all_reduce_sum(out);
        return out.to(x.scalar_type());
    }

    // QWEN4_PROFILE_LAYERS=1 时给 QSA 稀疏路径的子项计时（indexer / gather+attention）。
    std::chrono::steady_clock::time_point qsa_t0() const {
        return profile_layers() && device.is_cuda() ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
    }
    void qsa_mark(const char* what, std::chrono::steady_clock::time_point& t) const {
        if (!profile_layers() || !device.is_cuda()) return;
        c10::cuda::device_synchronize();
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[profile]       qsa %s %.2f ms\n", what, ms_between(t, now));
        t = now;
    }

    // QSA indexer：对本块的 query 选出可见的 token 下标 [B, T, budget + compress - 1]
    // （-1 = 无效），同时原地更新该层的压缩块 / tail 状态。x 是注意力块的输入（与
    // reference 的 indexer 调用一致）；seq_lens 是每个序列在本块之前已处理的 token 数。
    Tensor qsa_indexer_select(const LayerWeights& lw, const Tensor& x, const Tensor& positions,
                              const StateRef& s, int64_t li, const Tensor& seq_lens,
                              int64_t n_blocks, int64_t first_seq_len,
                              const std::string& dump_tag) {
        const size_t i = static_cast<size_t>(li);
        qsa::IndexerState st{(*s.qsa_ckpt)[i], (*s.qsa_itail)[i]};
        qsa::IndexerWeights iw{lw.indexer_qk, lw.indexer_q_norm, lw.indexer_k_norm};
        auto sidx = qsa::indexer_forward(icfg, iw, x, positions, seq_lens, st, n_blocks,
                                         first_seq_len, /*score_chunk=*/2048, li);
        debug_dump_i64("idx_l" + std::to_string(li) + "_" + dump_tag, sidx, "QWEN4_QSA_DUMP_IDX");
        return sidx;
    }

    // ---- DecoderLayer ----
    Tensor layer_forward(const LayerWeights& lw, Tensor h, const Tensor& positions,
                         const Tensor& ple_emb, const StateRef& s, int64_t li, bool step,
                         int64_t kv_len, bool timing, bool attn_full_capacity = false,
                         int64_t seq_offset = 0) {
        // timing 时按子块同步计时：PLE / attention 或 GDN 块（含 hc1）/ MoE 块（含 hc2）。
        auto mark = [&](const char* what, std::chrono::steady_clock::time_point& t) {
            if (!timing) return;
            c10::cuda::device_synchronize();
            const auto now = std::chrono::steady_clock::now();
            std::fprintf(stderr, "[profile]   layer %lld %-4s %.2f ms\n",
                         static_cast<long long>(li), what, ms_between(t, now));
            t = now;
        };
        auto t = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (lw.has_ple) {
            h = h + ple_forward(lw, h, ple_emb, s, step, seq_offset);
            mark("ple", t);
        }

        auto hc1 = ops::hyper_connection(h, lw.attn_hc.norm, lw.attn_hc.down, lw.attn_hc.up,
                                         lw.attn_hc.inject, cfg.hc_count, cfg.hidden_size,
                                         cfg.hc_lowrank, cfg.rms_norm_eps);
        auto a = lw.is_linear ? gdn_forward(lw, hc1.mixed, s, li, step, seq_offset)
                              : qsa_forward(lw, hc1.mixed, positions, s, li, step, kv_len,
                                            attn_full_capacity, seq_offset);
        h = h + (a.unsqueeze(-2) * hc1.inj.unsqueeze(-1)).flatten(-2);
        mark(lw.is_linear ? "gdn" : "qsa", t);

        auto hc2 = ops::hyper_connection(h, lw.mlp_hc.norm, lw.mlp_hc.down, lw.mlp_hc.up,
                                         lw.mlp_hc.inject, cfg.hc_count, cfg.hidden_size,
                                         cfg.hc_lowrank, cfg.rms_norm_eps);
        // MoE 按中间维切分：每卡只算 1/tp 的专家中间维，输出部分和 all-reduce。
        // router（moe_gate）与 shared_expert_gate 复制，各 rank 路由结果一致。
        // 输入保持 bf16：与 TP=1 的 router 输入、输出舍入点完全一致。
        auto moe_in = hc2.mixed;
        auto m = ops::moe_forward(moe_in, lw.moe_gate, lw.experts_gate_up, lw.experts_down,
                                  lw.shared_gate, lw.shared_up, lw.shared_down,
                                  lw.shared_expert_gate, cfg.num_experts, cfg.num_experts_per_tok,
                                  cfg.moe_intermediate_size / tp_world, cfg.hidden_size,
                                  cfg.norm_topk_prob);
        tp.all_reduce_sum(m);
        m = m.to(hc2.mixed.scalar_type());
        h = h + (m.unsqueeze(-2) * hc2.inj.unsqueeze(-1)).flatten(-2);
        mark("moe", t);
        return h;
    }

    // ---- 增量解码状态 ----
    // 状态向量按全局层号索引（40 项），非对应类型的层留空（undefined），
    // 这样 gdn_forward / qsa_forward 可以直接用层号取状态。
    DecodeState create_state() const {
        DecodeState st;
        const int64_t Hv = cfg.linear_num_value_heads / tp_world;
        const int64_t Dk = cfg.linear_key_head_dim, Dv = cfg.linear_value_head_dim;
        const int64_t conv_dim = cfg.linear_conv_dim() / tp_world;
        const int64_t gdn_span = (cfg.linear_conv_kernel_dim - 1) * 1;
        const int64_t ple_span = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        const int64_t Hk = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
        const int64_t D = cfg.head_dim;
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        const size_t n = static_cast<size_t>(cfg.num_hidden_layers);
        st.gdn_state.resize(n);
        st.gdn_conv.resize(n);
        st.qsa_k.resize(n);
        st.qsa_v.resize(n);
        st.qsa_ckpt.resize(n);
        st.qsa_itail.resize(n);
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const size_t i = static_cast<size_t>(l);
            if (cfg.is_linear_layer(l)) {
                st.gdn_state[i] = torch::zeros({1, Hv, Dk, Dv}, f32);
                st.gdn_conv[i] = torch::zeros({1, gdn_span, conv_dim}, bf16);
            } else {
                st.qsa_k[i] = torch::zeros({1, Hk, 0, D}, bf16);
                st.qsa_v[i] = torch::zeros({1, Hk, 0, D}, bf16);
                auto ix = alloc_indexer(1, 0);
                st.qsa_ckpt[i] = ix.blocks;
                st.qsa_itail[i] = ix.tail;
            }
        }
        if (ple_layer >= 0) {
            st.ple_conv = torch::zeros({1, ple_span, cfg.hc_hidden_size()}, bf16);
        }
        return st;
    }

    // QSA indexer 状态：压缩块容量与 KV 容量同步（kv_capacity / compress 个块）。
    qsa::IndexerState alloc_indexer(int64_t B, int64_t kv_capacity) const {
        return qsa::alloc_state(icfg, B, qsa::blocks_capacity(kv_capacity, icfg), device);
    }

    void reset_state(DecodeState& st) {
        for (auto& t : st.gdn_state) {
            if (t.defined()) t.zero_();
        }
        for (auto& t : st.gdn_conv) {
            if (t.defined()) t.zero_();
        }
        for (auto* v : {&st.qsa_ckpt, &st.qsa_itail}) {
            for (auto& t : *v) {
                if (t.defined()) t.zero_();
            }
        }
        if (st.ple_conv.defined()) st.ple_conv.zero_();
        st.position = 0;
        st.ids.clear();
        st.since_eos = 0;
        // kv_capacity 保留，复用已分配的 KV cache 显存。
    }

    void init_state(DecodeState& st) {
        if (st.gdn_state.empty()) {
            st = create_state();
        } else {
            reset_state(st);
        }
    }

    // KV cache 按需倍增扩容；capacity 是分配长度，有效长度由 position 决定。
    void ensure_kv_capacity(DecodeState& st, int64_t need) {
        if (need <= st.kv_capacity) return;
        // 绑定状态的容量由 BatchState 统一管理；单序列需要更大容量时先脱离批。
        if (st.batch) st = materialize(st);
        const int64_t new_cap =
            std::max<int64_t>(need, std::max<int64_t>(256, st.kv_capacity * 2));
        const int64_t Hk = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
        const int64_t D = cfg.head_dim;
        const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        for (size_t i = 0; i < st.qsa_k.size(); ++i) {
            if (!st.qsa_k[i].defined()) continue;
            auto nk = torch::zeros({1, Hk, new_cap, D}, bf16);
            auto nv = torch::zeros({1, Hk, new_cap, D}, bf16);
            if (st.kv_capacity > 0) {
                nk.narrow(2, 0, st.kv_capacity).copy_(st.qsa_k[i]);
                nv.narrow(2, 0, st.kv_capacity).copy_(st.qsa_v[i]);
            }
            st.qsa_k[i] = nk;
            st.qsa_v[i] = nv;
            auto ix = alloc_indexer(1, new_cap);
            if (st.qsa_ckpt[i].defined() && st.kv_capacity > 0) {
                const int64_t have = qsa::blocks_capacity(st.kv_capacity, icfg);
                ix.blocks.narrow(1, 0, have).copy_(st.qsa_ckpt[i].narrow(1, 0, have));
            }
            st.qsa_ckpt[i] = ix.blocks;  // tail 形状固定，保留
        }
        st.kv_capacity = new_cap;
    }

    // ---- 批处理绑定 ----
    // 把 st 的状态张量指向 batch 第 slot 行的 [1, ...] 视图（只是句柄操作，无 kernel）。
    void bind(DecodeState& st, const std::shared_ptr<BatchState>& bs, int64_t slot) {
        for (size_t i = 0; i < bs->gdn_state.size(); ++i) {
            if (bs->gdn_state[i].defined()) st.gdn_state[i] = bs->gdn_state[i].narrow(0, slot, 1);
            if (bs->gdn_conv[i].defined()) st.gdn_conv[i] = bs->gdn_conv[i].narrow(0, slot, 1);
            if (bs->qsa_k[i].defined()) st.qsa_k[i] = bs->qsa_k[i].narrow(0, slot, 1);
            if (bs->qsa_v[i].defined()) st.qsa_v[i] = bs->qsa_v[i].narrow(0, slot, 1);
            if (bs->qsa_ckpt[i].defined()) st.qsa_ckpt[i] = bs->qsa_ckpt[i].narrow(0, slot, 1);
            if (bs->qsa_itail[i].defined()) st.qsa_itail[i] = bs->qsa_itail[i].narrow(0, slot, 1);
        }
        if (bs->ple_conv.defined()) st.ple_conv = bs->ple_conv.narrow(0, slot, 1);
        st.batch = bs;
        st.slot = slot;
        st.kv_capacity = bs->kv_capacity;
        st.bind_gen = 0;
    }

    // 脱离批处理：把行视图复制成自有存储的单序列状态（标量字段不变）。
    DecodeState materialize(const DecodeState& st) {
        DecodeState out = st;
        for (auto* v : {&out.gdn_state, &out.gdn_conv, &out.qsa_k, &out.qsa_v, &out.qsa_ckpt,
                        &out.qsa_itail}) {
            for (auto& t : *v) {
                if (t.defined()) t = t.clone();
            }
        }
        if (out.ple_conv.defined()) out.ple_conv = out.ple_conv.clone();
        out.batch.reset();
        out.slot = -1;
        return out;
    }

    // 保证 sts[i] 绑定在返回的 BatchState 的第 i 行上，且 KV 容量 >= kv_need。
    //  * 已全部正确绑定且容量足够：直接复用（零拷贝）。
    //  * 已绑定但容量不足：只扩 KV（其余张量共享存储），重新绑定。
    //  * 否则（首次、成员或顺序变化、含未绑定/绑在别的批上的状态）：新建一个批，
    //    把各序列当前的状态拼成 [B, ...]，再绑定。之后每步都原地更新这些张量。
    std::shared_ptr<BatchState> acquire_batch(const std::vector<DecodeState*>& sts,
                                              int64_t kv_need) {
        const int64_t n = static_cast<int64_t>(sts.size());
        std::shared_ptr<BatchState> bs = sts[0]->batch;
        bool bound = bs != nullptr && bs->size == n;
        for (int64_t b = 0; bound && b < n; ++b) {
            const DecodeState& st = *sts[static_cast<size_t>(b)];
            bound = st.batch == bs && st.slot == b;
        }
        if (bound && bs->kv_capacity >= kv_need) return bs;
        if (std::getenv("QWEN4_PROFILE") != nullptr) {
            std::fprintf(stderr, "[profile] acquire_batch rebuild n=%lld kv_need=%lld bound=%d cap=%lld\n",
                         static_cast<long long>(n), static_cast<long long>(kv_need),
                         static_cast<int>(bound),
                         static_cast<long long>(bs ? bs->kv_capacity : -1));
        }

        auto nb = std::make_shared<BatchState>();
        nb->size = n;
        const int64_t Hk = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
        const int64_t D = cfg.head_dim;
        const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        const size_t L = w.layers.size();
        nb->qsa_k.resize(L);
        nb->qsa_v.resize(L);
        nb->qsa_ckpt.resize(L);
        nb->qsa_itail.resize(L);

        if (bound) {
            nb->gdn_state = bs->gdn_state;  // Tensor 句柄共享存储
            nb->gdn_conv = bs->gdn_conv;
            nb->ple_conv = bs->ple_conv;
            nb->qsa_itail = bs->qsa_itail;  // tail 形状固定，共享存储
            nb->kv_capacity = std::max<int64_t>(kv_need, std::max<int64_t>(256, bs->kv_capacity * 2));
            for (size_t i = 0; i < L; ++i) {
                if (!bs->qsa_k[i].defined()) continue;
                nb->qsa_k[i] = torch::zeros({n, Hk, nb->kv_capacity, D}, bf16);
                nb->qsa_v[i] = torch::zeros({n, Hk, nb->kv_capacity, D}, bf16);
                nb->qsa_k[i].narrow(2, 0, bs->kv_capacity).copy_(bs->qsa_k[i]);
                nb->qsa_v[i].narrow(2, 0, bs->kv_capacity).copy_(bs->qsa_v[i]);
                auto ix = alloc_indexer(n, nb->kv_capacity);
                const int64_t have = qsa::blocks_capacity(bs->kv_capacity, icfg);
                ix.blocks.narrow(1, 0, have).copy_(bs->qsa_ckpt[i].narrow(1, 0, have));
                nb->qsa_ckpt[i] = ix.blocks;
            }
        } else {
            nb->kv_capacity = std::max<int64_t>(kv_need, 256);
            for (const auto* st : sts) nb->kv_capacity = std::max(nb->kv_capacity, st->kv_capacity);
            nb->gdn_state.resize(L);
            nb->gdn_conv.resize(L);
            std::vector<Tensor> ss, cc, tt;
            for (size_t i = 0; i < L; ++i) {
                ss.clear();
                cc.clear();
                tt.clear();
                for (const auto* st : sts) {
                    ss.push_back(st->gdn_state[i]);
                    cc.push_back(st->gdn_conv[i]);
                    tt.push_back(st->qsa_itail[i]);
                }
                if (ss[0].defined()) {
                    // GDN 层：state / conv 历史形状固定，一次 cat 拼成 [B, ...]。
                    nb->gdn_state[i] = torch::cat(ss, /*dim=*/0);
                    nb->gdn_conv[i] = torch::cat(cc, /*dim=*/0);
                } else {
                    // QSA 层：各序列的 KV 容量可能不同，按最大容量分配后逐行拷入。
                    nb->qsa_k[i] = torch::zeros({n, Hk, nb->kv_capacity, D}, bf16);
                    nb->qsa_v[i] = torch::zeros({n, Hk, nb->kv_capacity, D}, bf16);
                    auto ix = alloc_indexer(n, nb->kv_capacity);
                    nb->qsa_ckpt[i] = ix.blocks;
                    nb->qsa_itail[i] = torch::cat(tt, /*dim=*/0);
                    for (int64_t b = 0; b < n; ++b) {
                        const DecodeState& st = *sts[static_cast<size_t>(b)];
                        if (!st.qsa_k[i].defined()) continue;
                        const int64_t have = std::min<int64_t>(st.qsa_k[i].size(2), nb->kv_capacity);
                        nb->qsa_k[i].narrow(0, b, 1).narrow(2, 0, have)
                            .copy_(st.qsa_k[i].narrow(2, 0, have));
                        nb->qsa_v[i].narrow(0, b, 1).narrow(2, 0, have)
                            .copy_(st.qsa_v[i].narrow(2, 0, have));
                        const int64_t haveb = std::min<int64_t>(st.qsa_ckpt[i].size(1) - 1,
                                                                qsa::blocks_capacity(nb->kv_capacity, icfg));
                        nb->qsa_ckpt[i].narrow(0, b, 1).narrow(1, 0, haveb)
                            .copy_(st.qsa_ckpt[i].narrow(1, 0, haveb));
                    }
                }
            }
            if (ple_layer >= 0) {
                std::vector<Tensor> ps;
                for (const auto* st : sts) ps.push_back(st->ple_conv);
                nb->ple_conv = torch::cat(ps, /*dim=*/0);
            }
        }
        for (int64_t b = 0; b < n; ++b) bind(*sts[static_cast<size_t>(b)], nb, b);
        return nb;
    }

    // ---- CUDA Graph：arena 与一步图前向 ----
    bool graph_wanted() const {
        // tp.hpp 的 all-reduce / all-gather 含 device_synchronize，不能进 capture。
        if (!device.is_cuda() || tp_world > 1) return false;
        if (std::getenv("QWEN4_DUMP_DIR") != nullptr || profile_layers()) return false;
        const char* v = std::getenv("QWEN4_CUDA_GRAPH");
        return !(v != nullptr && std::string(v) == "0");
    }

    // B -> 桶大小；超过 arena 行数时返回 -1（调用方走 eager）。
    int64_t graph_bucket_for(int64_t B) const {
        for (int64_t s : kGraphBuckets) {
            if (s >= B) return s <= graph_rows_ ? s : -1;
        }
        return -1;
    }

    // K/V 容量桶：256 起按 2 倍递增。
    static int64_t kv_capacity_bucket(int64_t need) {
        int64_t cap = 256;
        while (cap < need) cap *= 2;
        return cap;
    }

    // 分配 [rows, ...] 的全零 BatchState（arena 与 warmup 用的 scratch 共用）。
    std::shared_ptr<BatchState> allocate_arena(int64_t rows, int64_t cap) const {
        auto bs = std::make_shared<BatchState>();
        bs->size = rows;
        bs->kv_capacity = cap;
        const int64_t Hv = cfg.linear_num_value_heads / tp_world;
        const int64_t Dk = cfg.linear_key_head_dim, Dv = cfg.linear_value_head_dim;
        const int64_t conv_dim = cfg.linear_conv_dim() / tp_world;
        const int64_t gdn_span = cfg.linear_conv_kernel_dim - 1;  // dilation = 1
        const int64_t ple_span = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        const int64_t Hk = std::max<int64_t>(1, cfg.num_key_value_heads / tp_world);
        const int64_t D = cfg.head_dim;
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        const size_t L = w.layers.size();
        bs->gdn_state.resize(L);
        bs->gdn_conv.resize(L);
        bs->qsa_k.resize(L);
        bs->qsa_v.resize(L);
        bs->qsa_ckpt.resize(L);
        bs->qsa_itail.resize(L);
        for (size_t i = 0; i < L; ++i) {
            if (w.layers[i].is_linear) {
                bs->gdn_state[i] = torch::zeros({rows, Hv, Dk, Dv}, f32);
                bs->gdn_conv[i] = torch::zeros({rows, gdn_span, conv_dim}, bf16);
            } else {
                bs->qsa_k[i] = torch::zeros({rows, Hk, cap, D}, bf16);
                bs->qsa_v[i] = torch::zeros({rows, Hk, cap, D}, bf16);
                auto ix = alloc_indexer(rows, cap);
                bs->qsa_ckpt[i] = ix.blocks;
                bs->qsa_itail[i] = ix.tail;
            }
        }
        if (ple_layer >= 0) {
            bs->ple_conv = torch::zeros({rows, ple_span, cfg.hc_hidden_size()}, bf16);
        }
        return bs;
    }

    // arena 容量不足时重新分配：GDN state / conv 历史 / PLE conv 的形状与容量无关，直接
    // 共享存储；只重新分配 K/V 并拷入旧列。旧图引用的 K/V 地址随之失效，全部丢弃。
    // 显存不足时返回 false（arena 保持原样，本批走 eager；长上下文结束后图自动恢复）。
    bool grow_arena(int64_t kv_need) {
        const int64_t old_cap = arena_ ? arena_->kv_capacity : 0;
        const int64_t cap = kv_capacity_bucket(std::max(kv_need, old_cap * 2));
        std::shared_ptr<BatchState> nb;
        try {
            nb = allocate_arena(graph_rows_, cap);
            if (arena_) {
                nb->gdn_state = arena_->gdn_state;  // Tensor 句柄共享存储
                nb->gdn_conv = arena_->gdn_conv;
                nb->ple_conv = arena_->ple_conv;
                nb->qsa_itail = arena_->qsa_itail;
                for (size_t i = 0; i < nb->qsa_k.size(); ++i) {
                    if (!nb->qsa_k[i].defined()) continue;
                    nb->qsa_k[i].narrow(2, 0, old_cap).copy_(arena_->qsa_k[i]);
                    nb->qsa_v[i].narrow(2, 0, old_cap).copy_(arena_->qsa_v[i]);
                    const int64_t have = qsa::blocks_capacity(old_cap, icfg);
                    nb->qsa_ckpt[i].narrow(1, 0, have).copy_(arena_->qsa_ckpt[i].narrow(1, 0, have));
                }
            }
        } catch (const c10::OutOfMemoryError& e) {
            std::string msg = e.what();
            msg = msg.substr(0, msg.find('\n'));
            std::fprintf(stderr, "[graph] arena 扩容到 kv_capacity=%lld 显存不足，本批回退 eager：%s\n",
                         static_cast<long long>(cap), msg.c_str());
            arena_oom_until_ = graph_steps_ + 200;  // 之后一段时间不再尝试扩容
            return false;
        }
        arena_ = nb;
        // arena_row_gen_ 不重置：行号不变，行的代数要跨扩容延续（检测行被复用）。
        if (arena_row_gen_.size() != static_cast<size_t>(graph_rows_)) {
            arena_row_gen_.assign(static_cast<size_t>(graph_rows_), 0);
        }
        graph_failed_buckets_.clear();
        if (graphs_) graphs_->clear();
        return true;
    }

    // 把 st 的状态拷到 bs 第 r 行：GDN state / conv 历史 / PLE conv 全量，K/V 拷前
    // min(容量) 列（之后的列是残留数据，注意力按 position 屏蔽）。
    void copy_state_into_row(const DecodeState& st, BatchState& bs, int64_t r) const {
        for (size_t i = 0; i < bs.gdn_state.size(); ++i) {
            if (bs.gdn_state[i].defined()) bs.gdn_state[i].narrow(0, r, 1).copy_(st.gdn_state[i]);
            if (bs.gdn_conv[i].defined()) bs.gdn_conv[i].narrow(0, r, 1).copy_(st.gdn_conv[i]);
            if (!bs.qsa_k[i].defined()) continue;
            const int64_t have = std::min<int64_t>(st.qsa_k[i].size(2), bs.kv_capacity);
            bs.qsa_k[i].narrow(0, r, 1).narrow(2, 0, have).copy_(st.qsa_k[i].narrow(2, 0, have));
            bs.qsa_v[i].narrow(0, r, 1).narrow(2, 0, have).copy_(st.qsa_v[i].narrow(2, 0, have));
            const int64_t haveb = std::min<int64_t>(st.qsa_ckpt[i].size(1) - 1,
                                                    qsa::blocks_capacity(bs.kv_capacity, icfg));
            bs.qsa_ckpt[i].narrow(0, r, 1).narrow(1, 0, haveb)
                .copy_(st.qsa_ckpt[i].narrow(1, 0, haveb));
            bs.qsa_itail[i].narrow(0, r, 1).copy_(st.qsa_itail[i]);
        }
        if (bs.ple_conv.defined()) bs.ple_conv.narrow(0, r, 1).copy_(st.ple_conv);
    }

    // 图模式的批处理状态绑定。返回 false 表示 B 超过 arena 行数（调用方走 eager）。
    // 已在 arena 上且 slot < B 的保持原行（零拷贝）；其余（未绑定、或 slot >= B 需要
    // 下移）分配到 [0, B) 的空闲行并拷入。arena 容量不足时先扩容。
    //
    // 注意 arena 的 GDN state / conv 历史 / PLE conv 存储在扩容前后是共享的：状态从一行
    // 搬到另一行时直接 copy_ 会在交换式排列下覆盖尚未搬走的行，所以搬动前先把这类张量
    // 克隆成快照；目标行就是自己原行的（含扩容后的原行重绑）只改句柄不拷贝。
    bool acquire_arena(const std::vector<DecodeState*>& sts, int64_t kv_need,
                       std::vector<int64_t>& row_of) {
        const int64_t B = static_cast<int64_t>(sts.size());
        if (B > graph_rows_) return false;
        if (!arena_ || kv_need > arena_->kv_capacity) {
            if (graph_steps_ < arena_oom_until_) return false;
            if (!grow_arena(kv_need)) return false;
        }
        std::vector<bool> used(static_cast<size_t>(B), false);
        row_of.assign(static_cast<size_t>(B), -1);
        for (int64_t i = 0; i < B; ++i) {
            const DecodeState& st = *sts[static_cast<size_t>(i)];
            if (st.slot < 0 || st.slot >= B) continue;
            // 绑定在扩容前的旧 arena 上也一样：存储共享、K/V 已整行拷入新 arena，行号不变。
            if (st.batch != arena_ && !shares_arena_storage(st)) continue;
            TORCH_CHECK(!used[static_cast<size_t>(st.slot)], "acquire_arena: arena 第 ", st.slot,
                        " 行被两个 DecodeState 同时占用（拷贝出来的 DecodeState 不能当作两个"
                        "独立序列使用）");
            row_of[static_cast<size_t>(i)] = st.slot;
            used[static_cast<size_t>(st.slot)] = true;
        }
        int64_t next = 0;
        for (int64_t i = 0; i < B; ++i) {
            if (row_of[static_cast<size_t>(i)] >= 0) continue;
            while (used[static_cast<size_t>(next)]) ++next;
            row_of[static_cast<size_t>(i)] = next;
            used[static_cast<size_t>(next)] = true;
        }
        // 第一遍：原行（或扩容前 arena 的同一行）上的状态只重绑句柄；其余登记为待搬入。
        std::vector<DecodeState*> movers;
        std::vector<int64_t> mover_rows;
        for (int64_t i = 0; i < B; ++i) {
            DecodeState& st = *sts[static_cast<size_t>(i)];
            const int64_t r = row_of[static_cast<size_t>(i)];
            if (st.slot == r && shares_arena_storage(st)) {
                TORCH_CHECK(st.bind_gen == arena_row_gen_[static_cast<size_t>(r)],
                            "acquire_arena: 序列绑定的 arena 行已被别的序列复用（已绑定到 arena 的"
                            "DecodeState 离开批处理后不能再回到 forward_step_batch_*）");
                const int64_t gen = st.bind_gen;
                bind(st, arena_, r);  // 扩容后 K/V 句柄要指向新的张量
                st.bind_gen = gen;
                continue;
            }
            movers.push_back(&st);
            mover_rows.push_back(r);
        }
        // 第二遍：先快照所有与 arena 共享存储的源，再写入目标行。
        std::vector<DecodeState> snaps(movers.size());
        for (size_t m = 0; m < movers.size(); ++m) {
            const DecodeState& st = *movers[m];
            DecodeState& snap = snaps[m];
            snap = st;
            if (!shares_arena_storage(st)) continue;
            for (auto& t : snap.gdn_state) {
                if (t.defined()) t = t.clone();
            }
            for (auto& t : snap.gdn_conv) {
                if (t.defined()) t = t.clone();
            }
            if (snap.ple_conv.defined()) snap.ple_conv = snap.ple_conv.clone();
        }
        for (size_t m = 0; m < movers.size(); ++m) {
            DecodeState& st = *movers[m];
            copy_state_into_row(snaps[m], *arena_, mover_rows[m]);
            bind(st, arena_, mover_rows[m]);
            st.bind_gen = ++arena_row_gen_[static_cast<size_t>(mover_rows[m])];
        }
        return true;
    }

    // st 的 GDN state 是否就是 arena 的存储（arena 自身、或扩容前的旧 arena）。
    bool shares_arena_storage(const DecodeState& st) const {
        for (size_t i = 0; i < arena_->gdn_state.size(); ++i) {
            if (arena_->gdn_state[i].defined() && st.gdn_state[i].defined()) {
                return arena_->gdn_state[i].is_alias_of(st.gdn_state[i]);
            }
        }
        return false;
    }

    // 图模式的一步 decode 前向（warmup 与 capture 共用）：bs 的前 B 行是状态，原地更新。
    void graph_forward(const BatchState& bs, int64_t B, const Tensor& tokens,
                       const Tensor& positions, const Tensor& ple_emb, Tensor& out_logits,
                       Tensor& out_argmax) {
        torch::NoGradGuard guard;
        BatchState rows;  // 前 B 行的视图（只是句柄操作）
        rows.kv_capacity = bs.kv_capacity;
        auto views = [&](const std::vector<Tensor>& src, std::vector<Tensor>& dst) {
            dst.reserve(src.size());
            for (const auto& t : src) dst.push_back(t.defined() ? t.narrow(0, 0, B) : Tensor());
        };
        views(bs.gdn_state, rows.gdn_state);
        views(bs.gdn_conv, rows.gdn_conv);
        views(bs.qsa_k, rows.qsa_k);
        views(bs.qsa_v, rows.qsa_v);
        views(bs.qsa_ckpt, rows.qsa_ckpt);
        views(bs.qsa_itail, rows.qsa_itail);
        rows.ple_conv = bs.ple_conv.defined() ? bs.ple_conv.narrow(0, 0, B) : Tensor();
        auto h = embed_tokens_batch(tokens);
        h = run_layers(h, positions.view({B, 1}), ple_emb, state_ref(rows), /*step=*/true,
                       bs.kv_capacity, /*attn_full_capacity=*/true);
        auto logits = final_logits(h).select(1, 0);  // [B, vocab]
        out_logits.copy_(logits);
        out_argmax.copy_(logits.argmax(/*dim=*/-1));
    }

    // 把本步输入写进桶的固定页缓冲：占位行的 token / position / PLE 嵌入全 0，活跃行按
    // row_of 放到对应行。
    void fill_graph_inputs(GraphBucket& bk, const std::vector<int64_t>& tokens,
                           const std::vector<DecodeState*>& sts,
                           const std::vector<int64_t>& row_of) {
        const int64_t B = static_cast<int64_t>(sts.size());
        int64_t* tp = bk.pin_tokens.data_ptr<int64_t>();
        int64_t* pp = bk.pin_positions.data_ptr<int64_t>();
        std::fill(tp, tp + bk.B, static_cast<int64_t>(0));
        std::fill(pp, pp + bk.B, static_cast<int64_t>(0));
        for (int64_t i = 0; i < B; ++i) {
            tp[row_of[static_cast<size_t>(i)]] = tokens[static_cast<size_t>(i)];
            pp[row_of[static_cast<size_t>(i)]] = sts[static_cast<size_t>(i)]->position;
        }
        if (ple_layer < 0) return;
        const LayerWeights& lw = w.layers[static_cast<size_t>(ple_layer)];
        const int64_t H = ple.ngram_heads, D = lw.ple_shards[0].size(-1);
        Tensor emb = bk.pin_emb.view({bk.B, H * D});
        emb.zero_();
        std::vector<int64_t> nid(static_cast<size_t>(H));
        const int64_t stride = static_cast<int64_t>(D * lw.ple_shards[0].element_size());
        for (int64_t i = 0; i < B; ++i) {
            const DecodeState& st = *sts[static_cast<size_t>(i)];
            ngram_ids_last(st.ids, st.since_eos, nid.data());
            for (int64_t h = 0; h < H; ++h) nid[static_cast<size_t>(h)] -= ple.row_base;
            ple_gather_rows(nid.data(), H, lw,
                            static_cast<char*>(emb[row_of[static_cast<size_t>(i)]].data_ptr()),
                            stride);
        }
    }

    // 图路径的一步 decode。返回 false 表示本次没有走图（B 超过 arena 行数，或 capture
    // 失败已永久回退），且尚未修改任何状态，调用方走 eager 路径；true 表示已完成。
    bool step_batch_graph(const std::vector<int64_t>& tokens, const std::vector<DecodeState*>& sts,
                          bool want_logits, std::vector<int64_t>& next,
                          std::vector<std::vector<float>>* logits_out) {
        const int64_t B = static_cast<int64_t>(sts.size());
        const int64_t bucket = graph_bucket_for(B);
        if (bucket < 0) return false;
        int64_t kv_need = 0;
        for (const auto* st : sts) {
            TORCH_CHECK(st->position > 0, "step_batch: 序列尚未 prefill");
            kv_need = std::max(kv_need, st->position + 1);
        }
        ++graph_steps_;

        // 阶段 1：绑定行、必要时 capture。此阶段不改任何解码状态；capture 失败时本步回退
        // eager（显存不足只放弃这个桶，其他错误永久回退）。
        // acquire_arena 的检查（同一行被两个状态占用等）属于 API 误用，照常抛出。
        std::vector<int64_t> row_of;
        if (!acquire_arena(sts, kv_need, row_of)) return false;
        if (graph_failed_buckets_.count(bucket)) return false;  // 该桶 capture 曾 OOM
        GraphBucket* bk = graphs_->find(bucket);
        if (bk == nullptr) {
            // scratch 经 shared_ptr 的 shared_ptr 持有：warmup 结束后由 warm_done 释放，
            // capture 期间不再占显存。
            auto scratch = std::make_shared<std::shared_ptr<BatchState>>(
                allocate_arena(bucket, arena_->kv_capacity));
            auto warm = [this, scratch, bucket](const Tensor& t, const Tensor& p, const Tensor& e,
                                                Tensor& lo, Tensor& am) {
                graph_forward(**scratch, bucket, t, p, e, lo, am);
            };
            auto warm_done = [scratch]() { scratch->reset(); };
            auto step = [this, bucket](const Tensor& t, const Tensor& p, const Tensor& e,
                                       Tensor& lo, Tensor& am) {
                graph_forward(*arena_, bucket, t, p, e, lo, am);
            };
            try {
                bk = &graphs_->capture(bucket, arena_->kv_capacity, warm, step, warm_done);
                std::fprintf(stderr, "[graph] captured B=%lld kv_capacity=%lld in %.0f ms\n",
                             static_cast<long long>(bucket),
                             static_cast<long long>(arena_->kv_capacity), bk->capture_ms);
            } catch (const c10::OutOfMemoryError& e) {
                // 显存不够只是这个桶捕不了：其他桶照常，这个批大小走 eager。
                graph_failed_buckets_.insert(bucket);
                std::string msg = e.what();
                msg = msg.substr(0, msg.find('\n'));
                std::fprintf(stderr, "[graph] B=%lld capture 显存不足，该批大小回退 eager：%s\n",
                             static_cast<long long>(bucket), msg.c_str());
                return false;
            } catch (const std::exception& e) {
                disable_graph(e.what());
                return false;
            }
        }

        // 阶段 2：填输入、replay、取结果。
        for (int64_t i = 0; i < B; ++i) sts[static_cast<size_t>(i)]->ids.push_back(tokens[static_cast<size_t>(i)]);
        fill_graph_inputs(*bk, tokens, sts, row_of);
        bk->tokens.copy_(bk->pin_tokens, /*non_blocking=*/true);
        bk->positions.copy_(bk->pin_positions, /*non_blocking=*/true);
        bk->ple_emb.copy_(bk->pin_emb, /*non_blocking=*/true);
        bk->graph->replay();
        ++bk->replays;
        if (want_logits) {
            auto lg = bk->out_logits.to(torch::kFloat32).to(torch::kCPU).contiguous();  // [bucket, V]
            const int64_t V = lg.size(1);
            const float* p = lg.data_ptr<float>();
            logits_out->assign(static_cast<size_t>(B), {});
            for (int64_t i = 0; i < B; ++i) {
                const float* row = p + row_of[static_cast<size_t>(i)] * V;
                (*logits_out)[static_cast<size_t>(i)].assign(row, row + V);
            }
        }
        auto nx = bk->out_argmax.to(torch::kCPU);  // 本步唯一的同步点
        const int64_t* np = nx.data_ptr<int64_t>();
        next.resize(static_cast<size_t>(B));
        for (int64_t i = 0; i < B; ++i) {
            DecodeState& st = *sts[static_cast<size_t>(i)];
            const int64_t t = tokens[static_cast<size_t>(i)];
            next[static_cast<size_t>(i)] = np[row_of[static_cast<size_t>(i)]];
            st.since_eos = (t == ple.eos) ? 0 : st.since_eos + 1;
            st.position += 1;
        }
        return true;
    }

    void disable_graph(const std::string& why) {
        graph_broken_ = true;
        graphs_.reset();
        arena_.reset();  // 已绑定的序列经自己的 shared_ptr 继续持有存储，eager 路径照常
        std::fprintf(stderr, "[graph] CUDA Graph 捕获失败，已回退 eager：%s\n", why.c_str());
    }

    // ---- embedding / 最终 logits ----
    // token id 向量（主机）-> 计算设备上的 [T] int64。
    Tensor ids_to_device(const std::vector<int64_t>& ids) {
        const int64_t T = static_cast<int64_t>(ids.size());
        auto idt = torch::from_blob(const_cast<int64_t*>(ids.data()), {T},
                                    torch::TensorOptions().dtype(torch::kLong))
                       .clone()
                       .to(device);
        return idt;
    }

    // idt: [N] int64（计算设备上）-> [N, hidden]。词表并行 embedding：本 rank 只持有
    // [rank*V/tp, (rank+1)*V/tp) 行，越界 token 置零后 all-reduce 得到完整 embedding。
    Tensor embed_rows(const Tensor& idt) {
        if (tp_world > 1) {
            const int64_t V_l = cfg.vocab_size / tp_world;
            auto local = idt - tp_rank * V_l;
            auto valid = (local >= 0) & (local < V_l);
            auto safe = local.clamp(0, V_l - 1);
            auto h = w.embed.index_select(0, safe);  // [N, hidden]
            h = h * valid.unsqueeze(-1).to(h.scalar_type());
            tp.all_reduce_sum(h);
            return h;
        }
        return w.embed.index_select(0, idt);
    }

    // 单序列 embedding：[1, T, hc*hidden]。
    Tensor embed_tokens(const std::vector<int64_t>& ids) {
        const int64_t T = static_cast<int64_t>(ids.size());
        auto h = embed_rows(ids_to_device(ids));
        h = h.reshape({1, T, cfg.hidden_size});
        return h.repeat({1, 1, cfg.hc_count});  // [1, T, hc*hidden]
    }

    // 批处理 decode 的 embedding：B 个序列各 1 个 token -> [B, 1, hc*hidden]。
    Tensor embed_tokens_batch(const Tensor& idt) {  // idt: [B] int64（计算设备上）
        const int64_t B = idt.size(0);
        auto h = embed_rows(idt);
        return h.reshape({B, 1, cfg.hidden_size}).repeat({1, 1, cfg.hc_count});
    }
    Tensor embed_tokens_batch(const std::vector<int64_t>& ids) {
        return embed_tokens_batch(ids_to_device(ids));
    }

    Tensor final_logits(const Tensor& h) {
        auto mixer = ops::hyper_connection(h, w.mixer.norm, w.mixer.down, w.mixer.up,
                                           w.mixer.inject, cfg.hc_count, cfg.hidden_size,
                                           cfg.hc_lowrank, cfg.rms_norm_eps);
        debug_dump("mixer", mixer.mixed);
        // 词表并行 lm_head：本 rank 算 [1,T,V/tp]，all-gather 拼成完整 logits。
        auto logits = linear_fwd(mixer.mixed, w.lm_head);
        return tp.all_gather_last_dim(logits);  // [1, T, vocab]
    }

    // 所有层走一遍。h: [B, T, hc*hidden]，positions: [B, T]，ple_emb: [B, T, ple_embed_dim]
    // （计算设备上，或未定义）；状态在 s 上原地更新。step=true 时 T=1，kv_len 是本步最长的
    // KV 长度（= max(position)+1，调用方已保证容量足够）；attn_full_capacity=true 时 QSA 对
    // K/V 全容量做 mask 注意力（批处理路径），否则按 kv_len narrow（单序列 step()）。
    // step=false 时 seq_offset 是状态里已有的 token 数：0 = 从空状态整段 prefill，
    // >0 = 分块 prefill 的一块（见 prefill_chunk）。
    Tensor run_layers(Tensor h, const Tensor& positions, const Tensor& ple_emb,
                      const StateRef& s, bool step, int64_t kv_len, bool attn_full_capacity = false,
                      int64_t seq_offset = 0) {
        // QWEN4_PROFILE_LAYERS=1：打印每层耗时（每层同步一次）。
        const bool timing = profile_layers() && device.is_cuda();
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto t0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            h = layer_forward(w.layers[static_cast<size_t>(l)], h, positions, ple_emb, s, l, step,
                              kv_len, timing, attn_full_capacity, seq_offset);
            if (timing) {
                c10::cuda::device_synchronize();
                std::fprintf(stderr, "[profile] layer %lld (%s%s) %.2f ms\n", static_cast<long long>(l),
                             w.layers[static_cast<size_t>(l)].is_linear ? "gdn" : "qsa",
                             w.layers[static_cast<size_t>(l)].has_ple ? "+ple" : "",
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count());
            }
            debug_dump("layer_" + std::to_string(l), h);
        }
        return h;
    }

    // 位置向量 -> 设备上的 [1, n]：begin..begin+n-1（单序列整段 prefill 为 0..T-1）。
    Tensor positions_arange(int64_t begin, int64_t n) {
        return torch::arange(begin, begin + n,
                             torch::TensorOptions().dtype(torch::kLong).device(device))
            .view({1, n});
    }

    Tensor positions_to_device(const std::vector<int64_t>& pos) {
        const int64_t B = static_cast<int64_t>(pos.size());
        return torch::from_blob(const_cast<int64_t*>(pos.data()), {B},
                                torch::TensorOptions().dtype(torch::kLong))
            .clone()
            .to(device)
            .view({B, 1});
    }

    // ---- 全前向（A/B 对照用）：返回 [1, T, vocab] logits ----
    Tensor forward(const std::vector<int64_t>& ids) {
        torch::NoGradGuard guard;
        const int64_t T = static_cast<int64_t>(ids.size());
        TORCH_CHECK(T > 0, "forward: 空输入");
        // 不保留状态：用一份临时 DecodeState 承接各层写出的 state / KV，返回后即释放。
        DecodeState scratch = create_state();
        ensure_kv_capacity(scratch, T);
        auto h = embed_tokens(ids);
        debug_dump("emb", h);
        auto positions = positions_arange(0, T);
        Tensor ple_emb;
        if (ple_layer >= 0) ple_emb = ple_embed(compute_ngram_ids(ids));
        h = run_layers(h, positions, ple_emb, state_ref(scratch), /*step=*/false, T);
        return final_logits(h);
    }

    // ---- prefill：一次处理整个 prompt，填充 state，返回最后位置 logits [1, vocab] ----
    Tensor prefill(const std::vector<int64_t>& ids, DecodeState& st) {
        torch::NoGradGuard guard;
        const int64_t T = static_cast<int64_t>(ids.size());
        TORCH_CHECK(T > 0, "prefill: 空输入");
        init_state(st);
        // QWEN4_TRACE_PREFILL=FILE：用 torch profiler 抓整段 prefill 的 Chrome trace。
        const char* trace_path = std::getenv("QWEN4_TRACE_PREFILL");
        std::optional<torch::autograd::profiler::RecordProfile> trace;
        if (trace_path != nullptr && *trace_path != '\0') trace.emplace(trace_path);
        auto h = prefill_chunk(ids, st, 0, T);
        trace.reset();
        // 只对最后一个位置算 lm_head：全序列的 fp32 logits 在 64K 时是 [1,64K,V/tp] ≈ 30 GB。
        return final_logits(h.narrow(1, T - 1, 1)).select(1, 0);  // [1, vocab]
    }

    // ---- 批量 prefill：B 个等长 prompt 一次前向，返回每个序列最后位置的 logits [B, vocab] ----
    // 12 个 64K 请求串行 prefill 要 54 s，先入批的请求要等全部 prefill 完才拿到首 token，
    // TPOT 被摊薄；批量 prefill 让所有序列同时产出首 token，TPOT 就等于纯 decode 时间。
    Tensor prefill_batch(const std::vector<std::vector<int64_t>>& prompts,
                         std::vector<DecodeState>& sts) {
        torch::NoGradGuard guard;
        const int64_t B = static_cast<int64_t>(prompts.size());
        TORCH_CHECK(B > 0 && static_cast<int64_t>(sts.size()) == B, "prefill_batch: size mismatch");
        const int64_t T = static_cast<int64_t>(prompts[0].size());
        TORCH_CHECK(T > 0, "prefill_batch: 空输入");
        for (const auto& p : prompts) {
            TORCH_CHECK(static_cast<int64_t>(p.size()) == T, "prefill_batch: 需要等长 prompt");
        }
        for (auto& st : sts) {
            if (st.gdn_state.empty()) st = create_state();
            TORCH_CHECK(st.position == 0, "prefill_batch: 需要空状态");
        }
        std::vector<DecodeState*> ptrs;
        ptrs.reserve(static_cast<size_t>(B));
        for (auto& st : sts) ptrs.push_back(&st);
        auto bs = acquire_batch(ptrs, T);

        // 按 T 分块：一次前向处理 [begin, begin+n) 的 B 个序列。整段 12×64K 的隐状态
        // [12,65536,8192] bf16 就有 12.9 GB，必须分块。
        const int64_t chunk = std::max<int64_t>(256, kPrefillBatchChunk);
        const int64_t ctx = ple.ngram_size - 1;
        int64_t n_last = 0;
        Tensor h;  // 最后一块的隐状态（只对最后位置算 lm_head）
        for (int64_t begin = 0; begin < T; begin += chunk) {
            const int64_t n = std::min(chunk, T - begin);
            n_last = n;
            std::vector<int64_t> flat;
            flat.reserve(static_cast<size_t>(B * n));
            for (const auto& p : prompts) {
                flat.insert(flat.end(), p.begin() + static_cast<std::ptrdiff_t>(begin),
                            p.begin() + static_cast<std::ptrdiff_t>(begin + n));
            }
            auto ids = torch::from_blob(flat.data(), {B, n}, torch::TensorOptions().dtype(torch::kLong))
                           .clone()
                           .to(device);
            h = embed_rows(ids.reshape({B * n})).reshape({B, n, cfg.hidden_size});
            h = h.repeat({1, 1, cfg.hc_count});
            Tensor ple_emb;
            if (ple_layer >= 0) {
                std::vector<Tensor> parts;
                parts.reserve(static_cast<size_t>(B));
                for (int64_t b = 0; b < B; ++b) {
                    const auto& p = prompts[static_cast<size_t>(b)];
                    std::vector<int64_t> prev(static_cast<size_t>(ctx), ple.eos);
                    for (int64_t i = 0; i < ctx; ++i) {
                        const int64_t g = begin - ctx + i;
                        if (g >= 0) prev[static_cast<size_t>(i)] = p[static_cast<size_t>(g)];
                    }
                    int64_t since_eos = 0;
                    for (int64_t g = 0; g < begin; ++g) {
                        since_eos = (p[static_cast<size_t>(g)] == ple.eos) ? 0 : since_eos + 1;
                    }
                    std::vector<int64_t> seg(p.begin() + static_cast<std::ptrdiff_t>(begin),
                                             p.begin() + static_cast<std::ptrdiff_t>(begin + n));
                    parts.push_back(compute_ngram_ids(seg, prev, since_eos));
                }
                ple_emb = ple_embed(torch::cat(parts, /*dim=*/0));  // [B, n, ple_embed_dim]
            }
            auto positions =
                (torch::arange(n, torch::TensorOptions().dtype(torch::kLong).device(device)) + begin)
                    .view({1, n})
                    .expand({B, n})
                    .contiguous();
            h = run_layers(h, positions, ple_emb, state_ref(*bs), /*step=*/false, begin + n,
                           /*attn_full_capacity=*/false, /*seq_offset=*/begin);
        }
        for (int64_t b = 0; b < B; ++b) {
            DecodeState& st = sts[static_cast<size_t>(b)];
            st.ids = prompts[static_cast<size_t>(b)];
            st.since_eos = 0;
            for (int64_t t : st.ids) st.since_eos = (t == ple.eos) ? 0 : st.since_eos + 1;
            st.position = T;
        }
        // 只对最后位置算 lm_head（全序列 logits 在 64K 时是 [B,64K,V] 不可行）。
        return final_logits(h.narrow(1, n_last - 1, 1)).select(1, 0);  // [B, vocab]
    }

    // ---- 分块 prefill 的一块：处理 prompt[begin, begin+n)，返回本块隐状态 [1, n, hc*hidden] ----
    // st 必须已处理 prompt[:begin]（首块：begin == 0 且 st.position == 0）。
    //   * 位置 / RoPE 为 begin..begin+n-1；QSA 的 K/V 追加到 cache 的 [begin, begin+n)，
    //     本块 query 看得见 cache[:begin+n]（因果只在块内，见 qsa_attention_cont）；
    //   * GDN / PLE 的 causal conv 用 st 里的 conv 历史左填充，块后写回最后几个 token；
    //     GDN 的 recurrent state 以 st.gdn_state 为初值，块后写回；
    //   * PLE n-gram 的上文与段内位置取自 st.ids / st.since_eos，块后追加本块 token。
    Tensor prefill_chunk(const std::vector<int64_t>& prompt, DecodeState& st, int64_t begin,
                         int64_t n) {
        torch::NoGradGuard guard;
        const int64_t pos = st.position;
        TORCH_CHECK(begin >= 0 && n > 0 && begin + n <= static_cast<int64_t>(prompt.size()),
                    "prefill_chunk: 非法的 [begin, begin+n) = [", begin, ", ", begin + n, ")");
        TORCH_CHECK(pos == begin, "prefill_chunk: state 已处理 ", pos, " 个 token，与 begin=",
                    begin, " 不符（需从空状态按顺序处理）");
        if (st.gdn_state.empty()) st = create_state();  // 默认构造的 state 惰性初始化
        // 容量在进层之前一次保证（绑定的 state 容量不够时会脱离批、按单序列扩容）。
        ensure_kv_capacity(st, pos + n);
        std::vector<int64_t> ids(prompt.begin() + static_cast<std::ptrdiff_t>(begin),
                                 prompt.begin() + static_cast<std::ptrdiff_t>(begin + n));
        auto h = embed_tokens(ids);
        debug_dump("emb", h);
        auto positions = positions_arange(pos, n);
        Tensor ple_emb;
        if (ple_layer >= 0) ple_emb = ple_embed(compute_ngram_ids_chunk(st, ids));
        h = run_layers(h, positions, ple_emb, state_ref(st), /*step=*/false, pos + n,
                       /*attn_full_capacity=*/false, /*seq_offset=*/pos);
        st.ids.insert(st.ids.end(), ids.begin(), ids.end());
        for (int64_t t : ids) st.since_eos = (t == ple.eos) ? 0 : st.since_eos + 1;
        st.position = pos + n;
        return h;
    }

    // ---- decode：单 token 增量前向，返回 logits [1, vocab] ----
    Tensor step(int64_t token, DecodeState& st) {
        torch::NoGradGuard guard;
        TORCH_CHECK(st.position > 0, "step: 需要先 prefill");
        const int64_t pos = st.position;
        const int64_t since_eos_prev = st.since_eos;
        st.ids.push_back(token);
        ensure_kv_capacity(st, pos + 1);
        auto h = embed_tokens({token});
        debug_dump("emb", h);
        auto positions = positions_to_device({pos});
        Tensor ple_emb;
        if (ple_layer >= 0) ple_emb = ple_embed(compute_ngram_ids_last(st.ids, since_eos_prev));
        h = run_layers(h, positions, ple_emb, state_ref(st), /*step=*/true, pos + 1);
        st.since_eos = (token == ple.eos) ? 0 : since_eos_prev + 1;
        st.position = pos + 1;
        auto logits = final_logits(h);  // [1, 1, vocab]
        return logits.select(1, 0);     // [1, vocab]
    }

    // ---- 批处理 decode：B 个序列各推进 1 个 token，返回 logits [B, 1, vocab] ----
    Tensor step_batch(const std::vector<int64_t>& tokens, const std::vector<DecodeState*>& sts) {
        torch::NoGradGuard guard;
        const int64_t B = static_cast<int64_t>(tokens.size());
        TORCH_CHECK(B > 0 && static_cast<int64_t>(sts.size()) == B, "step_batch: size mismatch");
        std::vector<int64_t> pos(static_cast<size_t>(B));
        int64_t kv_len = 0;
        for (int64_t b = 0; b < B; ++b) {
            DecodeState& st = *sts[static_cast<size_t>(b)];
            TORCH_CHECK(st.position > 0, "step_batch: 序列 ", b, " 尚未 prefill");
            pos[static_cast<size_t>(b)] = st.position;
            kv_len = std::max(kv_len, st.position + 1);
            st.ids.push_back(tokens[static_cast<size_t>(b)]);
        }
        // 把这 B 个状态绑到一个 BatchState 的 [B, ...] 张量上（已绑定时零拷贝）。
        {
            int64_t pmin = pos[0], pmax = pos[0];
            for (int64_t b = 1; b < B; ++b) {
                pmin = std::min(pmin, pos[static_cast<size_t>(b)]);
                pmax = std::max(pmax, pos[static_cast<size_t>(b)]);
            }
            step_same_pos = (pmin == pmax);
        }
        const bool prof = std::getenv("QWEN4_PROFILE") != nullptr;
        auto tck = [] { return std::chrono::steady_clock::now(); };
        auto el = [](std::chrono::steady_clock::time_point a) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a)
                .count();
        };
        auto t0 = tck();
        std::shared_ptr<BatchState> bs = acquire_batch(sts, kv_len);
        const double t_acq = el(t0);
        t0 = tck();
        Tensor ple_emb;
        if (ple_layer >= 0) ple_emb = ple_embed(ngram_ids_last_batch(sts));
        const double t_ple = el(t0);
        t0 = tck();
        auto h = embed_tokens_batch(tokens);
        debug_dump("emb", h);
        auto positions = positions_to_device(pos);
        const double t_emb = el(t0);
        t0 = tck();
        h = run_layers(h, positions, ple_emb, state_ref(*bs), /*step=*/true, kv_len,
                       /*attn_full_capacity=*/true);
        const double t_layers = el(t0);
        t0 = tck();
        auto lg = final_logits(h);
        const double t_head = el(t0);
        if (prof) {
            std::fprintf(stderr,
                         "[profile] step_batch B=%lld acq=%.1f ple=%.1f emb=%.1f layers=%.1f head=%.1f\n",
                         static_cast<long long>(B), t_acq, t_ple, t_emb, t_layers, t_head);
        }
        return lg;
        for (int64_t b = 0; b < B; ++b) {
            DecodeState& st = *sts[static_cast<size_t>(b)];
            const int64_t t = tokens[static_cast<size_t>(b)];
            st.since_eos = (t == ple.eos) ? 0 : st.since_eos + 1;
            st.position += 1;
        }
    }

    std::vector<int64_t> step_batch_argmax(const std::vector<int64_t>& tokens,
                                           std::vector<DecodeState>& states) {
        std::vector<DecodeState*> sts;
        sts.reserve(states.size());
        for (auto& s : states) sts.push_back(&s);
        // CUDA Graph：已捕获的桶只做一次 replay；未启用 / 超过 arena 行数 / 捕获失败时
        // 返回 false，走下面的 eager 路径。
        if (graphs_) {
            std::vector<int64_t> next;
            if (step_batch_graph(tokens, sts, /*want_logits=*/false, next, nullptr)) return next;
        }
        const bool prof = std::getenv("QWEN4_PROFILE") != nullptr;
        auto t0 = std::chrono::steady_clock::now();
        auto logits = step_batch(tokens, sts);  // [B, 1, vocab]
        const double t_fwd = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count();
        t0 = std::chrono::steady_clock::now();
        // argmax 在 GPU 上做，只把 B 个 int64 拷回主机（本步唯一一次设备同步）。
        auto next = logits.select(1, 0).argmax(/*dim=*/-1).to(torch::kCPU);
        const double t_arg = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count();
        if (prof) {
            std::fprintf(stderr, "[profile] argmax B=%lld fwd=%.1f argmax=%.1f\n",
                         static_cast<long long>(tokens.size()), t_fwd, t_arg);
        }
        return to_int64_vec(next);
    }

    std::vector<std::vector<float>> step_batch_logits(const std::vector<int64_t>& tokens,
                                                      std::vector<DecodeState>& states) {
        std::vector<DecodeState*> sts;
        sts.reserve(states.size());
        for (auto& s : states) sts.push_back(&s);
        if (graphs_) {
            std::vector<int64_t> next;
            std::vector<std::vector<float>> out;
            if (step_batch_graph(tokens, sts, /*want_logits=*/true, next, &out)) return out;
        }
        auto logits = step_batch(tokens, sts).select(1, 0).to(torch::kFloat32).to(torch::kCPU).contiguous();
        const int64_t B = logits.size(0), V = logits.size(1);
        std::vector<std::vector<float>> out(static_cast<size_t>(B));
        const float* p = logits.data_ptr<float>();
        for (int64_t b = 0; b < B; ++b) {
            out[static_cast<size_t>(b)].assign(p + b * V, p + (b + 1) * V);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

Engine::Engine(const std::filesystem::path& model_dir, EngineOptions options)
    : impl_(std::make_unique<Impl>(model_dir, options)) {}

Engine::~Engine() = default;

const TextConfig& Engine::config() const { return impl_->cfg; }

void Engine::load_weights() { impl_->load_weights(); }

std::string Engine::describe() const {
    const auto& c = impl_->cfg;
    std::ostringstream os;
    os << "Qwen4-35B-A3B\n";
    os << "  layers=" << c.num_hidden_layers << " hidden=" << c.hidden_size
       << " hc=" << c.hc_count << " (residual width " << c.hc_hidden_size() << ")\n";
    os << "  attn: q_heads=" << c.num_attention_heads << " kv_heads=" << c.num_key_value_heads
       << " head_dim=" << c.head_dim << " rope_dim=" << c.rotary_dim() << "\n";
    os << "  linear: k_heads=" << c.linear_num_key_heads << " v_heads="
       << c.linear_num_value_heads << " head_dim=" << c.linear_key_head_dim
       << " conv=" << c.linear_conv_kernel_dim << "\n";
    os << "  moe: experts=" << c.num_experts << " top_k=" << c.num_experts_per_tok
       << " inter=" << c.moe_intermediate_size << " shared="
       << c.shared_expert_intermediate_size << "\n";
    os << "  qsa: indexer_heads=" << c.indexer_n_heads << " budget=" << c.indexer_budget
       << " compress=" << c.indexer_compress_ratio << "\n";
    os << "  ple: layers=";
    for (size_t i = 0; i < c.ple_layer_ids.size(); ++i) {
        if (i) os << ',';
        os << c.ple_layer_ids[i];
    }
    os << " ngram=" << c.ngram_size << " heads=" << c.ngram_heads()
       << " head_dim=" << c.ngram_head_dim() << " shards=" << c.split_ngram_parts << "\n";
    os << "  files=" << impl_->index.num_files() << " tensors=" << impl_->index.num_tensors()
       << " total=" << (impl_->index.total_bytes() >> 20) << " MiB\n";
    os << "  index-check=" << impl_->index_tensors << " tensors, "
       << (impl_->index_bytes >> 20) << " MiB\n";
    os << "  device=" << impl_->opts.device << " eos=" << impl_->eos_token_id << "\n";
    os << "  cuda-graph=" << (impl_->graphs_ ? "on" : "off") << " (batch decode, max batch "
       << impl_->graph_rows_ << ")\n";
    if (impl_->tp_world > 1) {
        os << "  tp=" << impl_->tp_world << " rank=" << impl_->tp_rank << "/"
           << impl_->tp_world << " device=" << impl_->device.str()
           << " (每卡只加载 1/" << impl_->tp_world << " 权重)\n";
    }
    if (impl_->loaded) {
        os << "  loaded=" << impl_->load_tensors << " tensors, "
           << (impl_->load_bytes >> 20) << " MiB in " << impl_->load_seconds << "s";
        if (impl_->tp_world > 1) {
            os << " (per-rank shard, 1/" << impl_->tp_world << " of "
               << (impl_->index_bytes >> 20) << " MiB)";
        }
        os << "\n";
    } else {
        os << "  loaded=no (weights are loaded lazily on first generate)\n";
    }
    if (impl_->device.is_cuda()) {
        const auto stats =
            c10::cuda::CUDACachingAllocator::getDeviceStats(impl_->device.index());
        os << "  cuda mem: allocated=" << (stats.allocated_bytes[0].current >> 20)
           << " MiB reserved=" << (stats.reserved_bytes[0].current >> 20) << " MiB\n";
    }
    if (impl_->problems.empty()) {
        os << "  validation: OK\n";
    } else {
        os << "  validation: " << impl_->problems.size() << " problem(s)\n";
        for (const auto& p : impl_->problems) os << "    - " << p << "\n";
    }
    return os.str();
}

std::vector<Result> Engine::generate(const std::vector<Request>& requests) {
    impl_->load_weights();
    // QWEN4_FULL_RECOMPUTE=1：走旧的每步全量重算路径，用于 A/B 对照。
    const bool full_recompute = std::getenv("QWEN4_FULL_RECOMPUTE") != nullptr;
    // QWEN4_PROFILE=1：把 prefill / 每步 decode 耗时打到 stderr。
    const bool profile = std::getenv("QWEN4_PROFILE") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a,
                 std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto copy_logits = [](const torch::Tensor& t, std::vector<float>& dst) {
        auto last = t.to(torch::kFloat32).to(torch::kCPU).contiguous();
        dst.assign(last.data_ptr<float>(), last.data_ptr<float>() + last.numel());
    };
    // QWEN4_DUMP_STEP_LOGITS=DIR：把 prefill / 每步 logits 落盘，用于 A/B 精度对比。
    const char* step_dump_dir = std::getenv("QWEN4_DUMP_STEP_LOGITS");
    auto dump_step = [&](const std::string& name, const torch::Tensor& t) {
        if (step_dump_dir == nullptr || *step_dump_dir == '\0') return;
        std::vector<float> v;
        copy_logits(t, v);
        std::ofstream f(std::string(step_dump_dir) + "/" + name + ".f32", std::ios::binary);
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
    };

    std::vector<Result> out;
    out.reserve(requests.size());
    for (const auto& r : requests) {
        TORCH_CHECK(!r.prompt.empty(), "generate: prompt 不能为空");
        Result res;
        if (full_recompute) {
            std::vector<int64_t> ids = r.prompt;
            const auto t0 = now();
            auto logits = impl_->forward(ids);  // [1, T, vocab]
            if (profile) {
                std::fprintf(stderr, "[profile] full forward T=%lld %.2f ms\n",
                             static_cast<long long>(ids.size()), ms(t0, now()));
            }
            if (r.want_logits) {
                copy_logits(logits.select(1, logits.size(1) - 1), res.logits);
            }
            for (int64_t i = 0; i < r.max_new_tokens; ++i) {
                dump_step("old_" + std::to_string(i), logits.select(1, logits.size(1) - 1));
                const int64_t next =
                    logits.select(1, logits.size(1) - 1).argmax(/*dim=*/-1).item<int64_t>();
                res.tokens.push_back(next);
                if (!r.ignore_eos && impl_->eos_token_id >= 0 && next == impl_->eos_token_id) {
                    res.finish_reason = "stop";
                    break;
                }
                if (i + 1 < r.max_new_tokens) {
                    ids.push_back(next);
                    const auto t1 = now();
                    logits = impl_->forward(ids);
                    if (profile) {
                        std::fprintf(stderr, "[profile] full forward T=%lld %.2f ms\n",
                                     static_cast<long long>(ids.size()), ms(t1, now()));
                    }
                }
            }
        } else {
            // prefill 一次 + 循环 decode：每步只处理 1 个 token。
            DecodeState st = impl_->create_state();
            const auto t0 = now();
            auto logits = impl_->prefill(r.prompt, st);  // [1, vocab]
            if (profile) {
                std::fprintf(stderr, "[profile] prefill T=%lld %.2f ms\n",
                             static_cast<long long>(r.prompt.size()), ms(t0, now()));
            }
            if (r.want_logits) copy_logits(logits, res.logits);
            dump_step("prefill", logits);
            double decode_ms = 0.0;
            int64_t decode_steps = 0;
            // QWEN4_TRACE=FILE：用 torch profiler 抓 decode 循环的 Chrome trace，
            // 用于定位 kernel 级热点。
            const char* trace_path = std::getenv("QWEN4_TRACE");
            std::optional<torch::autograd::profiler::RecordProfile> trace;
            if (trace_path != nullptr && *trace_path != '\0' && r.max_new_tokens > 1) {
                trace.emplace(trace_path);
            }
            for (int64_t i = 0; i < r.max_new_tokens; ++i) {
                const int64_t next = logits.argmax(/*dim=*/-1).item<int64_t>();
                res.tokens.push_back(next);
                if (!r.ignore_eos && impl_->eos_token_id >= 0 && next == impl_->eos_token_id) {
                    res.finish_reason = "stop";
                    break;
                }
                if (i + 1 < r.max_new_tokens) {
                    const auto t1 = now();
                    logits = impl_->step(next, st);
                    const double dt = ms(t1, now());
                    decode_ms += dt;
                    ++decode_steps;
                    dump_step("step_" + std::to_string(i), logits);
                    if (profile) {
                        std::fprintf(stderr, "[profile] decode step %lld %.2f ms\n",
                                     static_cast<long long>(i), dt);
                    }
                }
            }
            if (profile && decode_steps > 0) {
                std::fprintf(stderr, "[profile] decode avg %.2f ms over %lld steps\n",
                             decode_ms / static_cast<double>(decode_steps),
                             static_cast<long long>(decode_steps));
            }
        }
        if (res.finish_reason.empty()) res.finish_reason = "length";
        out.push_back(std::move(res));
    }
    return out;
}

DecodeState Engine::create_state() const { return impl_->create_state(); }

std::vector<float> Engine::forward_prefill(const std::vector<int64_t>& tokens,
                                           DecodeState& state) {
    impl_->load_weights();
    auto logits = impl_->prefill(tokens, state);  // [1, vocab]
    std::vector<float> out;
    auto last = logits.to(torch::kFloat32).to(torch::kCPU).contiguous();
    out.assign(last.data_ptr<float>(), last.data_ptr<float>() + last.numel());
    return out;
}

std::vector<float> Engine::forward_step(int64_t token, DecodeState& state) {
    impl_->load_weights();
    auto logits = impl_->step(token, state);  // [1, vocab]
    std::vector<float> out;
    auto last = logits.to(torch::kFloat32).to(torch::kCPU).contiguous();
    out.assign(last.data_ptr<float>(), last.data_ptr<float>() + last.numel());
    return out;
}

std::vector<std::vector<float>> Engine::forward_prefill_batch(
    const std::vector<std::vector<int64_t>>& prompts, std::vector<DecodeState>& states) {
    impl_->load_weights();
    auto logits = impl_->prefill_batch(prompts, states);  // [B, vocab]
    auto cpu = logits.to(torch::kFloat32).to(torch::kCPU).contiguous();
    const int64_t B = cpu.size(0), V = cpu.size(1);
    std::vector<std::vector<float>> out(static_cast<size_t>(B));
    const float* p = cpu.data_ptr<float>();
    for (int64_t b = 0; b < B; ++b) {
        out[static_cast<size_t>(b)].assign(p + b * V, p + (b + 1) * V);
    }
    return out;
}

size_t Engine::forward_prefill_chunk(const std::vector<int64_t>& prompt, DecodeState& state,
                                     size_t begin, int64_t max_chunk, std::vector<float>* out_last) {
    impl_->load_weights();
    TORCH_CHECK(begin < prompt.size(), "forward_prefill_chunk: begin=", begin,
                " 已到 prompt 末尾（", prompt.size(), " 个 token）");
    TORCH_CHECK(max_chunk > 0, "forward_prefill_chunk: max_chunk 必须为正");
    const int64_t n =
        std::min<int64_t>(max_chunk, static_cast<int64_t>(prompt.size() - begin));
    auto h = impl_->prefill_chunk(prompt, state, static_cast<int64_t>(begin), n);
    const size_t end = begin + static_cast<size_t>(n);
    // 只在最后一块算 lm_head，且只对最后一个位置（见 prefill 的显存说明）。
    if (end == prompt.size() && out_last) {
        auto logits = impl_->final_logits(h.narrow(1, n - 1, 1)).select(1, 0);  // [1, vocab]
        auto last = logits.to(torch::kFloat32).to(torch::kCPU).contiguous();
        out_last->assign(last.data_ptr<float>(), last.data_ptr<float>() + last.numel());
    }
    return end;
}

std::vector<int64_t> Engine::forward_step_batch_argmax(const std::vector<int64_t>& tokens,
                                                       std::vector<DecodeState>& states) {
    impl_->load_weights();
    TORCH_CHECK(!tokens.empty() && tokens.size() == states.size(),
                "forward_step_batch_argmax: tokens 与 states 数量不一致或为空");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> out = impl_->step_batch_argmax(tokens, states);
    if (std::getenv("QWEN4_PROFILE") != nullptr) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr, "[profile] batch step B=%zu %.2f ms\n", tokens.size(), ms);
    }
    return out;
}

std::vector<std::vector<float>> Engine::forward_step_batch(const std::vector<int64_t>& tokens,
                                                           std::vector<DecodeState>& states) {
    impl_->load_weights();
    TORCH_CHECK(!tokens.empty() && tokens.size() == states.size(),
                "forward_step_batch: tokens 与 states 数量不一致或为空");
    return impl_->step_batch_logits(tokens, states);
}

}  // namespace qwen4
