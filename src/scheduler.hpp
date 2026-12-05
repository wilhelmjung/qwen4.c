// qwen4.c 连续批处理调度器（continuous batching）。
//
// 职责：把并发的生成请求合并成一个 decode batch。
//   * 新请求先 prefill 一次（Engine::forward_prefill），得到首 token；
//   * 所有已 prefill 且未结束的请求每轮各喂 1 个 token，合并成一次
//     Engine::forward_step_batch_argmax；
//   * 命中 EOS、达到 max_tokens、或客户端断开（on_token 返回 false / cancel()）
//     的请求在下一轮开始时移出 batch。
//
// TP lockstep：TP>1 时每个 rank 一个进程，engine 的每次前向都含集合通信，所有
// rank 必须以相同顺序执行相同的 engine 调用。做法：
//   * rank 0（leader）持有 HTTP 连接与请求队列，每轮把「移除哪些 slot、prefill
//     哪些 prompt、给每个存活 slot 喂哪个 token」编码成 Command，经
//     TpContext::broadcast 发给其余 rank；
//   * 其余 rank（follower）不监听端口，阻塞等 Command，再执行同一套 apply()；
//   * 只有 leader 调 on_token 并产出结果，follower 算出的 argmax 直接丢弃。
//
// 状态存储：DecodeState 放在 scheduler 的连续向量 states_ 里（所有 rank 同构、
// 同序），因为 Engine::forward_step_batch_argmax 的入参就是
// std::vector<DecodeState>&，而 DecodeState 只能 move 不能 copy（拷贝共享存储）。
// ActiveReq 只承载请求元数据与回调，仅 leader 使用。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "model.hpp"
#include "tp.hpp"

namespace qwen4 {

// states_ 的扩容与删除只能 move：拷贝 DecodeState 会共享同一份存储。
static_assert(std::is_nothrow_move_constructible_v<DecodeState> &&
                  std::is_nothrow_move_assignable_v<DecodeState>,
              "DecodeState must be nothrow-movable: Scheduler only moves states");

struct ActiveReq {
    std::vector<int64_t> prompt;
    int64_t max_tokens = 32;         // 生成上限（含 prefill 产出的首 token）
    bool ignore_eos = false;
    std::vector<int64_t> generated;  // 已产出 token（含首 token）
    int64_t next_token = -1;         // 下一轮喂给 engine 的 token
    bool prefilled = false;          // 已 prefill，已进入 batch
    bool done = false;               // 已结束：leader 收尾后，下一轮移出 batch
    bool cancelled = false;          // 客户端断开
    std::string finish_reason;       // "stop" | "length" | "cancelled"
    // 每产出一个 token 调一次；返回 false 表示客户端已断开。
    std::function<bool(int64_t)> on_token;
};

struct SchedulerConfig {
    int max_batch = 16;            // batch 内序列数上限，超出的请求排队
    int64_t max_context = 131072;  // prompt + max_tokens 上限（准入校验）
    int64_t eos_token_id = -1;     // < 0 表示不按 EOS 截停
};

class Scheduler {
public:
    Scheduler(Engine& engine, SchedulerConfig cfg, bool leader)
        : engine_(engine), cfg_(cfg), leader_(leader) {
        // 容量一次留足：之后 emplace_back 不会触发重分配。
        states_.reserve(static_cast<std::size_t>(std::max(1, cfg_.max_batch)));
    }

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // ---- leader（rank 0 或单卡）----
    void submit(std::shared_ptr<ActiveReq> req) { queued_.push_back(std::move(req)); }

    // 客户端断开：排队中的请求直接作废，已在 batch 里的在下一轮移出。
    static void cancel(ActiveReq& req) {
        if (req.done) return;
        req.cancelled = true;
        req.done = true;
        req.finish_reason = "cancelled";
        req.on_token = nullptr;
    }

    bool has_work() const { return !states_.empty() || !queued_.empty(); }

    // 一轮调度：组装 Command ->（TP>1）广播 -> apply。返回 false 表示无事可做。
    bool step(const TpContext* tp) {
        TORCH_CHECK(active_.size() == states_.size(), "scheduler: leader slot 表与状态表不一致");
        Command cmd;
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i]->done) cmd.remove.push_back(static_cast<int32_t>(i));
            else cmd.step.push_back(active_[i]->next_token);
        }
        const std::size_t survivors = active_.size() - cmd.remove.size();
        const std::size_t capacity = static_cast<std::size_t>(cfg_.max_batch) > survivors
                                         ? static_cast<std::size_t>(cfg_.max_batch) - survivors
                                         : 0;
        std::vector<std::shared_ptr<ActiveReq>> admitted;
        while (!queued_.empty() && admitted.size() < capacity) {
            std::shared_ptr<ActiveReq> req = std::move(queued_.front());
            queued_.pop_front();
            if (req->done) {  // 排队期间客户端断开
                finished_.push_back(std::move(req));
                continue;
            }
            cmd.prefill.push_back(&req->prompt);
            admitted.push_back(std::move(req));
        }
        if (cmd.remove.empty() && cmd.step.empty() && cmd.prefill.empty()) return false;

        if (tp != nullptr && tp->enabled()) {
            std::vector<uint8_t> buf;
            encode(cmd, buf);
            tp->broadcast(buf);
        }
        apply(cmd, admitted);
        ++steps_;
        return true;
    }

    std::vector<std::shared_ptr<ActiveReq>> take_finished() { return std::move(finished_); }

    // leader 退出前通知 follower 一起停机。
    static void broadcast_shutdown(const TpContext& tp) {
        Command cmd;
        cmd.shutdown = true;
        std::vector<uint8_t> buf;
        encode(cmd, buf);
        tp.broadcast(buf);
    }

    // ---- follower（rank > 0）----
    // 阻塞等待 leader 的 Command 并执行，直到收到 shutdown 才返回。不主动响应
    // 停止信号：是否停机由 leader 广播决定，避免 rank 之间失步。
    void run_follower(const TpContext& tp) {
        std::vector<std::vector<int64_t>> storage;
        std::vector<uint8_t> buf;
        while (true) {
            buf.clear();
            tp.broadcast(buf);
            const Command cmd = decode(buf, storage);
            if (cmd.shutdown) return;
            apply(cmd, {});
        }
    }

    // ---- 观测 ----
    std::size_t running() const { return states_.size(); }
    std::size_t waiting() const { return queued_.size(); }
    uint64_t steps() const { return steps_; }
    const SchedulerConfig& config() const { return cfg_; }

private:
    // 一轮的执行计划。remove 的下标指向「本轮开始时」的 slot 表。
    // follower 端 prefill 指向 decode() 的 storage；leader 端指向请求自带的 prompt。
    struct Command {
        bool shutdown = false;
        std::vector<int32_t> remove;
        std::vector<const std::vector<int64_t>*> prefill;
        std::vector<int64_t> step;
    };

    // 所有 rank 以相同顺序执行：remove -> step -> prefill。
    // follower 的 leader_ 为 false：没有 ActiveReq，结果直接丢弃。
    void apply(const Command& cmd, const std::vector<std::shared_ptr<ActiveReq>>& admitted) {
        TORCH_CHECK(cmd.remove.size() <= states_.size(), "scheduler: remove 数超过 slot 数");
        for (auto it = cmd.remove.rbegin(); it != cmd.remove.rend(); ++it) {
            const std::size_t idx = static_cast<std::size_t>(*it);
            TORCH_CHECK(idx < states_.size(), "scheduler: remove 下标越界");
            states_.erase(states_.begin() + static_cast<std::ptrdiff_t>(idx));
            if (leader_) {
                finished_.push_back(std::move(active_[idx]));
                active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
        if (!cmd.step.empty()) {
            TORCH_CHECK(cmd.step.size() == states_.size(), "scheduler: step 数与 slot 数不一致");
            const std::vector<int64_t> next = engine_.forward_step_batch_argmax(cmd.step, states_);
            if (leader_) {
                TORCH_CHECK(next.size() == active_.size(), "scheduler: 批 step 返回数量不符");
                for (std::size_t i = 0; i < next.size(); ++i) deliver(*active_[i], next[i]);
            }
        }
        for (std::size_t k = 0; k < cmd.prefill.size(); ++k) {
            states_.emplace_back();
            const std::vector<float> logits = engine_.forward_prefill(*cmd.prefill[k], states_.back());
            if (leader_) {
                const std::shared_ptr<ActiveReq>& req = admitted.at(k);
                req->prefilled = true;
                active_.push_back(req);
                deliver(*req, argmax(logits));
            }
        }
    }

    // 产出一个 token：推给客户端，然后判断 EOS / max_tokens。
    void deliver(ActiveReq& req, int64_t tok) {
        req.generated.push_back(tok);
        if (req.on_token && !req.on_token(tok)) {
            cancel(req);
            return;
        }
        if (!req.ignore_eos && cfg_.eos_token_id >= 0 && tok == cfg_.eos_token_id) {
            req.done = true;
            req.finish_reason = "stop";
            return;
        }
        if (static_cast<int64_t>(req.generated.size()) >= req.max_tokens) {
            req.done = true;
            req.finish_reason = "length";
            return;
        }
        req.next_token = tok;
    }

    static int64_t argmax(const std::vector<float>& logits) {
        TORCH_CHECK(!logits.empty(), "scheduler: prefill 没有返回 logits");
        return static_cast<int64_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    // 线格式（同机字节序）：i32 kind, i32 n_remove, i32 n_prefill, i32 n_step，
    // 随后 n_remove × i32、n_prefill × (i32 len + len × i64)、n_step × i64。
    // kind: 0 = 执行本轮，1 = shutdown。
    static void put(std::vector<uint8_t>& out, const void* src, std::size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        out.insert(out.end(), p, p + n);
    }

    static void encode(const Command& cmd, std::vector<uint8_t>& out) {
        out.clear();
        const int32_t kind = cmd.shutdown ? 1 : 0;
        const int32_t n_remove = static_cast<int32_t>(cmd.remove.size());
        const int32_t n_prefill = static_cast<int32_t>(cmd.prefill.size());
        const int32_t n_step = static_cast<int32_t>(cmd.step.size());
        put(out, &kind, sizeof(kind));
        put(out, &n_remove, sizeof(n_remove));
        put(out, &n_prefill, sizeof(n_prefill));
        put(out, &n_step, sizeof(n_step));
        for (const int32_t r : cmd.remove) put(out, &r, sizeof(r));
        for (const auto* p : cmd.prefill) {
            const int32_t len = static_cast<int32_t>(p->size());
            put(out, &len, sizeof(len));
            if (len > 0) put(out, p->data(), static_cast<std::size_t>(len) * sizeof(int64_t));
        }
        for (const int64_t t : cmd.step) put(out, &t, sizeof(t));
    }

    // storage 承接 prefill 的 token，Command::prefill 指向它的元素。
    static Command decode(const std::vector<uint8_t>& in,
                          std::vector<std::vector<int64_t>>& storage) {
        std::size_t off = 0;
        auto take = [&](std::size_t n) -> const uint8_t* {
            TORCH_CHECK(n <= in.size() - off, "scheduler: command 被截断");
            const uint8_t* p = in.data() + off;
            off += n;
            return p;
        };
        auto i32 = [&] {
            int32_t v = 0;
            std::memcpy(&v, take(sizeof(v)), sizeof(v));
            return v;
        };
        auto i64 = [&] {
            int64_t v = 0;
            std::memcpy(&v, take(sizeof(v)), sizeof(v));
            return v;
        };

        Command cmd;
        const int32_t kind = i32();
        const int32_t n_remove = i32();
        const int32_t n_prefill = i32();
        const int32_t n_step = i32();
        TORCH_CHECK(kind == 0 || kind == 1, "scheduler: 未知 command 类型 ", kind);
        TORCH_CHECK(n_remove >= 0 && n_prefill >= 0 && n_step >= 0,
                    "scheduler: command 计数为负");
        // 每个 prefill 条目至少 4 字节；防止损坏的计数触发巨额 reserve。
        TORCH_CHECK(static_cast<std::size_t>(n_prefill) * sizeof(int32_t) <= in.size(),
                    "scheduler: command 长度与计数不符");
        cmd.shutdown = kind == 1;
        for (int32_t i = 0; i < n_remove; ++i) cmd.remove.push_back(i32());
        storage.clear();
        storage.reserve(static_cast<std::size_t>(n_prefill));
        for (int32_t i = 0; i < n_prefill; ++i) {
            const int32_t len = i32();
            TORCH_CHECK(len >= 0, "scheduler: prompt 长度为负");
            const std::size_t bytes = static_cast<std::size_t>(len) * sizeof(int64_t);
            const uint8_t* src = take(bytes);
            storage.emplace_back(static_cast<std::size_t>(len));
            if (bytes > 0) std::memcpy(storage.back().data(), src, bytes);
            cmd.prefill.push_back(&storage.back());
        }
        for (int32_t i = 0; i < n_step; ++i) cmd.step.push_back(i64());
        TORCH_CHECK(off == in.size(), "scheduler: command 尾部有多余字节");
        return cmd;
    }

    Engine& engine_;
    SchedulerConfig cfg_;
    bool leader_;

    std::vector<DecodeState> states_;  // 所有 rank 同构：下标即 slot
    std::vector<std::shared_ptr<ActiveReq>> active_;  // 仅 leader，与 states_ 同序
    std::deque<std::shared_ptr<ActiveReq>> queued_;   // 仅 leader：等待 prefill
    std::vector<std::shared_ptr<ActiveReq>> finished_;  // 仅 leader：待 leader 收尾
    uint64_t steps_ = 0;
};

}  // namespace qwen4
