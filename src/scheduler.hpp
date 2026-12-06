// qwen4.c 连续批处理调度器（continuous batching，prefill 分块插在 decode 步之间）。
//
// 职责：把并发的生成请求合并成一个 decode batch，并把 prefill 切成块插到 decode
// 步之间，长 prompt 不会卡住其它请求的解码。
//   * 新请求先进入 prefill 队列（prefilling slot）。每个 tick 只对一个 slot 做一块
//     prefill（Engine::forward_prefill_chunk，最多 SchedulerConfig::prefill_chunk 个
//     token），做完立刻回到 decode step；
//   * 多个请求同时 prefill 时轮转：每轮选「最久没被安排过块」的那个；
//   * 某个请求的 prompt 全部处理完（offset == prompt.size()）时取 argmax 作为首
//     token 推给客户端（TTFT = 首块开始到首 token），请求进入 decode batch（active）；
//   * 所有已 prefill 且未结束的请求每轮各喂 1 个 token，合并成一次
//     Engine::forward_step_batch_argmax；
//   * 命中 EOS、达到 max_tokens、或客户端断开（on_token 返回 false / cancel()）
//     的请求在下一轮开始时移出。
//
// TP lockstep：TP>1 时每个 rank 一个进程，engine 的每次前向都含集合通信，所有
// rank 必须以相同顺序执行相同的 engine 调用。做法：
//   * rank 0（leader）持有 HTTP 连接与请求队列，每轮把「移除哪些 decode slot、
//     移除哪些 prefill slot、新接纳哪些 prompt、给每个存活 decode slot 喂哪个
//     token、对哪个 prefill slot 从哪个 offset 做多大的块」编码成 Command，经
//     TpContext::broadcast 发给其余 rank。prompt 只在接纳时传一次，之后的块只传
//     slot 下标与 offset；
//   * 其余 rank（follower）不监听端口，阻塞等 Command，再执行同一套 apply()；
//   * 只有 leader 调 on_token 并产出结果，follower 算出的 argmax 直接丢弃。
//
// 状态存储：DecodeState 分两张表，都是所有 rank 同构、同序的连续向量：
//   * states_：decode batch 的成员（Engine::forward_step_batch_argmax 的入参就是
//     std::vector<DecodeState>&）；
//   * prefill_states_：正在分块 prefill 的请求，完成时 move 进 states_。
// DecodeState 只能 move 不能 copy（拷贝共享存储）。ActiveReq 只承载请求元数据与
// 回调，仅 leader 使用；follower 用 prefill_prompts_ 保存收到的 prompt，与
// prefill_states_ 同序。
#pragma once

#include <algorithm>
#include <chrono>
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

using SchedClock = std::chrono::steady_clock;

struct ActiveReq {
    std::vector<int64_t> prompt;
    int64_t max_tokens = 32;         // 生成上限（含 prefill 产出的首 token）
    bool ignore_eos = false;
    std::vector<int64_t> generated;  // 已产出 token（含首 token）
    int64_t next_token = -1;         // 下一轮喂给 engine 的 token
    bool prefilled = false;          // prompt 已全部处理，已进入 decode batch
    bool done = false;               // 已结束：leader 收尾后，下一轮移出
    bool cancelled = false;          // 客户端断开
    std::string finish_reason;       // "stop" | "length" | "cancelled"
    // 分块 prefill 进度（仅 leader 使用）。
    std::size_t prefill_offset = 0;  // 下一块从 prompt 的这个 offset 开始
    uint64_t served_seq = 0;         // 最近一次被安排 prefill 块的序号，越小越先轮到
    SchedClock::time_point t_prefill_start{};  // 首块开始时刻（TTFT 起点）
    // 每产出一个 token 调一次；返回 false 表示客户端已断开。
    std::function<bool(int64_t)> on_token;
};

struct SchedulerConfig {
    int max_batch = 16;            // decode + prefilling 的序列数上限，超出的请求排队
    int64_t max_context = 131072;  // prompt + max_tokens 上限（准入校验）
    int64_t eos_token_id = -1;     // < 0 表示不按 EOS 截停
    int64_t prefill_chunk = 2048;  // 每个 tick 最多 prefill 的 token 数；<= 0 不限
};

class Scheduler {
public:
    Scheduler(Engine& engine, SchedulerConfig cfg, bool leader)
        : engine_(engine), cfg_(cfg), leader_(leader) {
        // 容量一次留足：之后 emplace_back / push_back 不会触发重分配。
        const std::size_t cap = static_cast<std::size_t>(std::max(1, cfg_.max_batch));
        states_.reserve(cap);
        prefill_states_.reserve(cap);
        prefill_prompts_.reserve(cap);
    }

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // ---- leader（rank 0 或单卡）----
    void submit(std::shared_ptr<ActiveReq> req) { queued_.push_back(std::move(req)); }

    // 客户端断开：排队中的请求直接作废，已在 decode / prefill 表里的在下一轮移出。
    static void cancel(ActiveReq& req) {
        if (req.done) return;
        req.cancelled = true;
        req.done = true;
        req.finish_reason = "cancelled";
        req.on_token = nullptr;
    }

    bool has_work() const {
        return !states_.empty() || !prefill_states_.empty() || !queued_.empty();
    }

    // 一轮调度：组装 Command ->（TP>1）广播 -> apply。返回 false 表示无事可做。
    bool step(const TpContext* tp) {
        TORCH_CHECK(active_.size() == states_.size(), "scheduler: leader slot 表与状态表不一致");
        TORCH_CHECK(prefill_reqs_.size() == prefill_states_.size(),
                    "scheduler: leader prefill 表与状态表不一致");
        Command cmd;
        // 有请求在 prefill 时本 tick 不推进 decode：让整批序列的 position 保持对齐，
        // decode 注意力才能走无 mask 的 flash 路径（带 mask 的 SDPA 会落 math 后端并把
        // K/V 展开成 [B,Hq,L,D]，B=12/L=64K 时每步多付 ~30 ms/序列）。
        // 代价是 prefill 期间 decode 暂停，与「阻塞式 prefill」的取舍一致。
        // 还有排队或正在 prefill 的请求时也不推进 decode：否则先入批的序列会领先几个
        // token，整批 position 从此错位，decode 注意力只能走带 mask 的 math 后端。
        const bool hold_decode = !prefill_reqs_.empty() || !queued_.empty();
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i]->done) cmd.remove.push_back(static_cast<int32_t>(i));
            else if (!hold_decode) cmd.step.push_back(active_[i]->next_token);
        }
        for (std::size_t i = 0; i < prefill_reqs_.size(); ++i) {
            if (prefill_reqs_[i]->done) cmd.premove.push_back(static_cast<int32_t>(i));
        }
        // 准入：decode 与 prefilling 的序列共用 max_batch 名额。
        const std::size_t survivors = active_.size() - cmd.remove.size();
        const std::size_t prefilling = prefill_reqs_.size() - cmd.premove.size();
        const std::size_t capacity =
            static_cast<std::size_t>(cfg_.max_batch) > survivors + prefilling
                ? static_cast<std::size_t>(cfg_.max_batch) - survivors - prefilling
                : 0;
        std::vector<std::shared_ptr<ActiveReq>> admitted;
        while (!queued_.empty() && admitted.size() < capacity) {
            std::shared_ptr<ActiveReq> req = std::move(queued_.front());
            queued_.pop_front();
            if (req->done) {  // 排队期间客户端断开
                finished_.push_back(std::move(req));
                continue;
            }
            admitted.push_back(std::move(req));
        }
        cmd.admit = static_cast<int32_t>(admitted.size());
        pick_chunk(cmd, admitted);
        if (cmd.remove.empty() && cmd.step.empty() && cmd.premove.empty() && cmd.admit == 0 &&
            cmd.chunk_slot < 0)
            return false;

        if (tp != nullptr && tp->enabled()) {
            std::vector<uint8_t> buf;
            encode(cmd, admitted, buf);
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
        encode(cmd, {}, buf);
        tp.broadcast(buf);
    }

    // ---- follower（rank > 0）----
    // 阻塞等待 leader 的 Command 并执行，直到收到 shutdown 才返回。不主动响应
    // 停止信号：是否停机由 leader 广播决定，避免 rank 之间失步。
    void run_follower(const TpContext& tp) {
        std::vector<uint8_t> buf;
        while (true) {
            buf.clear();
            tp.broadcast(buf);
            const Command cmd = decode(buf, prefill_prompts_);
            if (cmd.shutdown) return;
            apply(cmd, {});
        }
    }

    // ---- 观测 ----
    std::size_t running() const { return states_.size(); }
    std::size_t prefilling() const { return prefill_states_.size(); }
    std::size_t waiting() const { return queued_.size(); }
    uint64_t steps() const { return steps_; }
    const SchedulerConfig& config() const { return cfg_; }
    // 累计 prefill 块数 / 块内处理的 prompt token 数 / 已完成 prefill（拿到首 token）的请求数。
    uint64_t prefill_chunks() const { return prefill_chunks_; }
    uint64_t prefill_tokens() const { return prefill_tokens_; }
    uint64_t prefill_done() const { return ttft_count_; }
    // decode batch 步数（forward_step_batch_argmax 调用次数）。
    uint64_t decode_steps() const { return step_count_; }
    // 首块开始到首 token 的平均耗时（ms，仅 leader 有数据）。
    double avg_ttft_ms() const {
        return ttft_count_ > 0 ? ttft_ms_sum_ / static_cast<double>(ttft_count_) : 0.0;
    }
    // decode batch 一步（forward_step_batch_argmax）的平均耗时（ms）。
    double avg_step_ms() const {
        return step_count_ > 0 ? step_ms_sum_ / static_cast<double>(step_count_) : 0.0;
    }
    // 一个 prefill 块的平均耗时（ms）。
    double avg_prefill_chunk_ms() const {
        return prefill_chunks_ > 0 ? chunk_ms_sum_ / static_cast<double>(prefill_chunks_) : 0.0;
    }

private:
    // 一轮的执行计划。remove / premove 的下标指向「本轮开始时」的表；chunk_slot 指向
    // premove 与 admit 之后的 prefill 表。follower 端的 prompt 在 prefill_prompts_ 里，
    // leader 端在请求自带的 prompt 里。
    struct Command {
        bool shutdown = false;
        std::vector<int32_t> remove;   // 要移出的 decode slot
        std::vector<int64_t> step;     // 每个存活 decode slot 本轮的输入 token
        std::vector<int32_t> premove;  // 要移出的 prefill slot（升序）
        int32_t admit = 0;             // 本轮新接纳进 prefill 表的请求数
        int32_t chunk_slot = -1;       // 本轮做 prefill 块的 slot；< 0 表示不做
        int64_t chunk_begin = 0;       // 块起点（prompt 内 offset）
        int64_t chunk_size = 0;        // 块最多处理的 token 数
        bool batch_prefill = false;    // 本轮把 prefill 表里的全部请求一次批量 prefill
    };

    // 选出本轮做 prefill 块的请求：served_seq 最小者（并列时表中靠前的优先；新接纳的
    // served_seq 为 0，排在已服务过的之前）。已取消（本轮 premove）的不选。
    void pick_chunk(Command& cmd, const std::vector<std::shared_ptr<ActiveReq>>& admitted) const {
        const ActiveReq* chosen = nullptr;
        std::size_t chosen_idx = 0;
        for (std::size_t i = 0; i < prefill_reqs_.size(); ++i) {
            const ActiveReq& r = *prefill_reqs_[i];
            if (r.done) continue;
            if (chosen != nullptr && r.served_seq >= chosen->served_seq) continue;
            chosen = &r;
            // premove 之后，下标 i 之前被移除的条目不再占位。
            chosen_idx = i - static_cast<std::size_t>(std::count_if(
                             cmd.premove.begin(), cmd.premove.end(),
                             [&](int32_t p) { return static_cast<std::size_t>(p) < i; }));
        }
        const std::size_t kept = prefill_reqs_.size() - cmd.premove.size();
        for (std::size_t k = 0; k < admitted.size(); ++k) {
            const ActiveReq& r = *admitted[k];
            if (chosen != nullptr && r.served_seq >= chosen->served_seq) continue;
            chosen = &r;
            chosen_idx = kept + k;
        }
        if (chosen == nullptr) return;
        // 批量 prefill：prefill_chunk 足够大（>= 65536）时把表里所有请求一次前向，
        // 让它们同时产出首 token（否则先入批的请求要等全部 prefill 完，TPOT 被摊薄）。
        if (cfg_.prefill_chunk >= 65536) {
            cmd.batch_prefill = true;
            return;
        }
        TORCH_CHECK(chosen->prefill_offset < chosen->prompt.size(),
                    "scheduler: prefill 已完成的请求仍在 prefill 表");
        const int64_t remaining =
            static_cast<int64_t>(chosen->prompt.size() - chosen->prefill_offset);
        const int64_t cap = cfg_.prefill_chunk > 0 ? cfg_.prefill_chunk : INT64_MAX;
        cmd.chunk_slot = static_cast<int32_t>(chosen_idx);
        cmd.chunk_begin = static_cast<int64_t>(chosen->prefill_offset);
        cmd.chunk_size = std::min(cap, remaining);
    }

    // 所有 rank 以相同顺序执行：remove -> premove -> admit -> step -> chunk。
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
        TORCH_CHECK(cmd.premove.size() <= prefill_states_.size(),
                    "scheduler: prefill remove 数超过 slot 数");
        for (auto it = cmd.premove.rbegin(); it != cmd.premove.rend(); ++it) {
            const std::size_t idx = static_cast<std::size_t>(*it);
            TORCH_CHECK(idx < prefill_states_.size(), "scheduler: prefill remove 下标越界");
            prefill_states_.erase(prefill_states_.begin() + static_cast<std::ptrdiff_t>(idx));
            if (!leader_) {
                prefill_prompts_.erase(prefill_prompts_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
            if (leader_) {
                finished_.push_back(std::move(prefill_reqs_[idx]));
                prefill_reqs_.erase(prefill_reqs_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
        TORCH_CHECK(cmd.admit >= 0, "scheduler: admit 数为负");
        if (leader_) {
            TORCH_CHECK(admitted.size() == static_cast<std::size_t>(cmd.admit),
                        "scheduler: 接纳数与 Command 不符");
        }
        for (int32_t k = 0; k < cmd.admit; ++k) {
            // 首块前 state 必须是新 create_state()（forward_prefill_chunk 的约定）。
            prefill_states_.emplace_back(engine_.create_state());
            if (leader_) prefill_reqs_.push_back(admitted[static_cast<std::size_t>(k)]);
        }
        if (!cmd.step.empty()) {
            TORCH_CHECK(cmd.step.size() == states_.size(), "scheduler: step 数与 slot 数不一致");
            const SchedClock::time_point t0 = SchedClock::now();
            const std::vector<int64_t> next = engine_.forward_step_batch_argmax(cmd.step, states_);
            step_ms_sum_ += elapsed_ms(t0);
            ++step_count_;
            if (leader_) {
                TORCH_CHECK(next.size() == active_.size(), "scheduler: 批 step 返回数量不符");
                for (std::size_t i = 0; i < next.size(); ++i) deliver(*active_[i], next[i]);
            }
        }
        if (cmd.batch_prefill) run_batch_prefill();
        else if (cmd.chunk_slot >= 0) run_chunk(cmd);
    }

    // 把 prefill 表里的全部请求一次批量 prefill，各自取 argmax 作为首 token 后移入 decode batch。
    void run_batch_prefill() {
        if (prefill_states_.empty()) return;
        std::vector<std::vector<int64_t>> prompts;
        prompts.reserve(prefill_states_.size());
        for (std::size_t i = 0; i < prefill_states_.size(); ++i) {
            prompts.push_back(leader_ ? prefill_reqs_[i]->prompt : prefill_prompts_[i]);
        }
        const SchedClock::time_point t0 = SchedClock::now();
        const std::vector<std::vector<float>> logits =
            engine_.forward_prefill_batch(prompts, prefill_states_);
        chunk_ms_sum_ += elapsed_ms(t0);
        ++prefill_chunks_;
        for (const auto& p : prompts) prefill_tokens_ += static_cast<uint64_t>(p.size());
        TORCH_CHECK(logits.size() == prefill_states_.size(), "scheduler: 批量 prefill 返回数量不符");
        for (std::size_t i = 0; i < prefill_states_.size(); ++i) {
            states_.push_back(std::move(prefill_states_[i]));
            if (!leader_) continue;
            std::shared_ptr<ActiveReq> req = std::move(prefill_reqs_[i]);
            req->prefill_offset = req->prompt.size();
            req->prefilled = true;
            if (req->t_prefill_start == SchedClock::time_point{}) {
                req->t_prefill_start = SchedClock::now();
            }
            const auto it = std::max_element(logits[i].begin(), logits[i].end());
            const int64_t first = static_cast<int64_t>(it - logits[i].begin());
            active_.push_back(req);
            ttft_ms_sum_ += elapsed_ms(req->t_prefill_start);
            ++ttft_count_;
            deliver(*req, first);
        }
        prefill_states_.clear();
        if (leader_) prefill_reqs_.clear();
        else prefill_prompts_.clear();
    }

    // 对一个 prefill slot 做一块 prefill。prompt 处理完时把状态 move 进 decode batch，
    // leader 再取 argmax 作为首 token 推给客户端；否则记下新的 offset 等下一轮。
    void run_chunk(const Command& cmd) {
        const std::size_t slot = static_cast<std::size_t>(cmd.chunk_slot);
        TORCH_CHECK(slot < prefill_states_.size(), "scheduler: prefill 块的 slot 越界");
        TORCH_CHECK(cmd.chunk_begin >= 0 && cmd.chunk_size > 0, "scheduler: prefill 块参数非法");
        const std::size_t begin = static_cast<std::size_t>(cmd.chunk_begin);
        if (!leader_) {
            TORCH_CHECK(prefill_prompts_.size() == prefill_states_.size(),
                        "scheduler: follower prompt 表与状态表不一致");
        }
        const std::vector<int64_t>& prompt =
            leader_ ? prefill_reqs_[slot]->prompt : prefill_prompts_[slot];
        TORCH_CHECK(begin < prompt.size(), "scheduler: prefill 块 offset 越界");
        if (leader_ && prefill_reqs_[slot]->t_prefill_start == SchedClock::time_point{}) {
            prefill_reqs_[slot]->t_prefill_start = SchedClock::now();
        }
        std::vector<float> logits;
        const SchedClock::time_point t0 = SchedClock::now();
        const std::size_t end = engine_.forward_prefill_chunk(prompt, prefill_states_[slot], begin,
                                                             cmd.chunk_size, &logits);
        chunk_ms_sum_ += elapsed_ms(t0);
        TORCH_CHECK(end > begin && end <= prompt.size(), "scheduler: prefill 块未推进或越过 prompt 末尾");
        ++prefill_chunks_;
        prefill_tokens_ += static_cast<uint64_t>(end - begin);
        if (end < prompt.size()) {
            if (leader_) {
                ActiveReq& req = *prefill_reqs_[slot];
                req.prefill_offset = end;
                req.served_seq = ++served_counter_;
            }
            return;
        }
        states_.push_back(std::move(prefill_states_[slot]));
        prefill_states_.erase(prefill_states_.begin() + static_cast<std::ptrdiff_t>(slot));
        if (!leader_) {
            prefill_prompts_.erase(prefill_prompts_.begin() + static_cast<std::ptrdiff_t>(slot));
        }
        if (leader_) {
            std::shared_ptr<ActiveReq> req = std::move(prefill_reqs_[slot]);
            prefill_reqs_.erase(prefill_reqs_.begin() + static_cast<std::ptrdiff_t>(slot));
            req->prefill_offset = end;
            req->prefilled = true;
            active_.push_back(req);
            ttft_ms_sum_ += elapsed_ms(req->t_prefill_start);
            ++ttft_count_;
            deliver(*req, argmax(logits));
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

    static double elapsed_ms(SchedClock::time_point t0) {
        return std::chrono::duration<double, std::milli>(SchedClock::now() - t0).count();
    }

    // 线格式（同机字节序）：
    //   i32 kind, i32 n_remove, i32 n_step, i32 n_premove, i32 n_admit,
    //   i32 chunk_slot, i64 chunk_begin, i64 chunk_size，
    //   随后 n_remove × i32、n_step × i64、n_premove × i32、n_admit × (i32 len + len × i64)。
    // kind: 0 = 执行本轮，1 = shutdown。
    static void put(std::vector<uint8_t>& out, const void* src, std::size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        out.insert(out.end(), p, p + n);
    }

    static void encode(const Command& cmd, const std::vector<std::shared_ptr<ActiveReq>>& admitted,
                       std::vector<uint8_t>& out) {
        out.clear();
        TORCH_CHECK(admitted.size() == static_cast<std::size_t>(cmd.admit),
                    "scheduler: encode 接纳数与 Command 不符");
        const int32_t kind = cmd.shutdown ? 1 : 0;
        const int32_t n_remove = static_cast<int32_t>(cmd.remove.size());
        const int32_t n_step = static_cast<int32_t>(cmd.step.size());
        const int32_t n_premove = static_cast<int32_t>(cmd.premove.size());
        put(out, &kind, sizeof(kind));
        put(out, &n_remove, sizeof(n_remove));
        put(out, &n_step, sizeof(n_step));
        put(out, &n_premove, sizeof(n_premove));
        put(out, &cmd.admit, sizeof(cmd.admit));
        put(out, &cmd.chunk_slot, sizeof(cmd.chunk_slot));
        put(out, &cmd.chunk_begin, sizeof(cmd.chunk_begin));
        put(out, &cmd.chunk_size, sizeof(cmd.chunk_size));
        const int32_t bp = cmd.batch_prefill ? 1 : 0;
        put(out, &bp, sizeof(bp));
        for (const int32_t r : cmd.remove) put(out, &r, sizeof(r));
        for (const int64_t t : cmd.step) put(out, &t, sizeof(t));
        for (const int32_t r : cmd.premove) put(out, &r, sizeof(r));
        for (const auto& req : admitted) {
            const int32_t len = static_cast<int32_t>(req->prompt.size());
            put(out, &len, sizeof(len));
            if (len > 0) put(out, req->prompt.data(), static_cast<std::size_t>(len) * sizeof(int64_t));
        }
    }

    // follower 端：解析 Command，把新接纳的 prompt 追加到 storage（= prefill_prompts_）
    // 末尾；apply 里的 premove 会按同样的下标把 storage 与 prefill_states_ 对齐。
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
        const int32_t n_step = i32();
        const int32_t n_premove = i32();
        cmd.admit = i32();
        cmd.chunk_slot = i32();
        cmd.chunk_begin = i64();
        cmd.chunk_size = i64();
        cmd.batch_prefill = i32() != 0;
        TORCH_CHECK(kind == 0 || kind == 1, "scheduler: 未知 command 类型 ", kind);
        TORCH_CHECK(n_remove >= 0 && n_step >= 0 && n_premove >= 0 && cmd.admit >= 0,
                    "scheduler: command 计数为负");
        TORCH_CHECK(cmd.chunk_begin >= 0 && cmd.chunk_size >= 0,
                    "scheduler: command prefill 块参数为负");
        // 每个条目至少 4 字节：防止损坏的计数触发巨额 reserve。
        const std::size_t min_bytes =
            (static_cast<std::size_t>(n_remove) + static_cast<std::size_t>(n_premove) +
             static_cast<std::size_t>(cmd.admit)) *
                sizeof(int32_t) +
            static_cast<std::size_t>(n_step) * sizeof(int64_t);
        TORCH_CHECK(min_bytes <= in.size(), "scheduler: command 长度与计数不符");
        cmd.shutdown = kind == 1;
        for (int32_t i = 0; i < n_remove; ++i) cmd.remove.push_back(i32());
        for (int32_t i = 0; i < n_step; ++i) cmd.step.push_back(i64());
        for (int32_t i = 0; i < n_premove; ++i) cmd.premove.push_back(i32());
        storage.reserve(storage.size() + static_cast<std::size_t>(cmd.admit));
        for (int32_t i = 0; i < cmd.admit; ++i) {
            const int32_t len = i32();
            TORCH_CHECK(len >= 0, "scheduler: prompt 长度为负");
            const std::size_t bytes = static_cast<std::size_t>(len) * sizeof(int64_t);
            const uint8_t* src = take(bytes);
            storage.emplace_back(static_cast<std::size_t>(len));
            if (bytes > 0) std::memcpy(storage.back().data(), src, bytes);
        }
        TORCH_CHECK(off == in.size(), "scheduler: command 尾部有多余字节");
        return cmd;
    }

    Engine& engine_;
    SchedulerConfig cfg_;
    bool leader_;

    std::vector<DecodeState> states_;  // 所有 rank 同构：下标即 decode slot
    std::vector<std::shared_ptr<ActiveReq>> active_;  // 仅 leader，与 states_ 同序
    std::vector<DecodeState> prefill_states_;  // 所有 rank 同构：下标即 prefill slot
    std::vector<std::vector<int64_t>> prefill_prompts_;  // 仅 follower：各 prefill slot 的 prompt
    std::vector<std::shared_ptr<ActiveReq>> prefill_reqs_;  // 仅 leader，与 prefill_states_ 同序
    std::deque<std::shared_ptr<ActiveReq>> queued_;   // 仅 leader：等待接纳
    std::vector<std::shared_ptr<ActiveReq>> finished_;  // 仅 leader：待 leader 收尾
    uint64_t steps_ = 0;
    uint64_t served_counter_ = 0;  // 仅 leader：prefill 轮转用的单调序号
    // 指标（所有 rank 都在计，/metrics 只读 leader）。
    uint64_t prefill_chunks_ = 0;
    uint64_t prefill_tokens_ = 0;
    uint64_t step_count_ = 0;
    double step_ms_sum_ = 0.0;
    double chunk_ms_sum_ = 0.0;
    uint64_t ttft_count_ = 0;  // 仅 leader
    double ttft_ms_sum_ = 0.0;
};

}  // namespace qwen4
