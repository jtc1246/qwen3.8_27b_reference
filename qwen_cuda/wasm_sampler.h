#ifndef QWEN_CUDA_WASM_SAMPLER_H
#define QWEN_CUDA_WASM_SAMPLER_H

// 自定义采样: 请求带来的 wasm (用户 C++ 代码由 server 编译, 接口见 wasm_sampler/prelude.h) 在 WAMR 解释器里执行, 每个请求一个新实例
// 实例的生命周期: 加载 -> _initialize (全局构造) -> sampler_init(is_thinking, is_tool_call, custom_data, len) 一次 -> 每步 sample(fp16 logits) 一次; 下一个请求前卸载
// 每个槽一个 worker 线程 (本 so 创建的 musl 线程), 该槽的 WAMR 调用都在它里面执行: 调用方 (prefill / decode) 是 python 的 glibc 线程, 不能用 musl 的 malloc / errno / 锁
// 调用方把任务写进槽的 Job, futex 唤醒 worker; 采样可以先提交再等 (decode 时各槽的 wasm 并行执行); 不同槽的实例互不相关, WAMR 内存池分配有锁
// 第一次加载模块时才初始化 WAMR 和启动线程, 不用自定义采样就不占任何资源; 编译时没有 WAMR (QWEN_WAMR 未定义) 时接口照常存在, 加载直接报错
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#ifdef QWEN_WAMR
#include <immintrin.h>
#include <pthread.h>
#include "wasm_export.h"
#endif

namespace {

// 用户交互 (请求的 sample_options.enable_user_action): sample 里的 get_user_action 经 python (websocket) 转给客户端; 每个槽一个通道, 只用原子变量 + 直接 syscall 的 futex
// (python 的 glibc 线程会调用这里的函数, 不能碰 musl 的锁 / errno / malloc); native (该槽的 worker) 填好请求后阻塞, python 的服务线程直接读写 wasm 线性内存
// (native 给出的地址, 阻塞期间 wasm 不运行, 线性内存不会变) 后标记完成
// st: 0 空闲 -> 1 已提交 -> 2 python 读写中 -> 3 请求已发给客户端、等客户端消息 -> 2 -> 4 完成 -> 0; 取消时 native 把 1 / 3 改成 5 (放弃) 后抛异常, 2 时等 python 做完
// 绑定 (python 在 prefill 之前) 到解绑 (槽复用之前) 之间通道属于该请求; 已取消或未绑定时 native 一律抛异常终止 wasm, 不会卡住 worker
namespace UserAction {

const int MAXS = 8; // 与 WasmSampler::MAXS 相同
const uint32_t F_BOUND = 1, F_CONN = 2, F_CLOSED = 4, F_UA = 8, F_BACK = 16; // flags: 已绑定 (本槽当前请求开了用户交互或回退) / websocket 已连上 / 请求已取消 / 用户交互模式 / 回退模式
const uint32_t S_IDLE = 0, S_POSTED = 1, S_BUSY = 2, S_WAIT = 3, S_DONE = 4, S_ABANDON = 5;

struct Chan {
    std::atomic<uint32_t> flags{0}, st{0};
    std::atomic<uint32_t> ev{0}; // 提交请求 / 取消 / 解绑时 +1, python 服务线程在上面等
    std::atomic<uint32_t> wk{0}; // 完成 / 取消 / 解绑时 +1, native (get_user_action / 睡眠) 在上面等
    std::atomic<uint32_t> stage{0}; // 0 初始化阶段, 1 输出阶段 (第一次 sample 起)
    std::atomic<uint32_t> oc{0}; // 回退模式: 每次调用的自定义输出发布后 / 解绑时 +1, python 的输出转发线程在上面等
    std::atomic<uint32_t> ld{0}; // 本次绑定的 wasm 已加载 (输出 store 已重置): 绑定时清零, 之前 store 里还是上一个请求的输出, 不能给转发线程读
    int bw_max = 0; // 回退模式: 请求的 backward_max_steps (绑定时写, prefill / decode 线程读)
    uint64_t req[4] = {}; // native 地址: data, data_len, result, result_buf_size
    int64_t ret = 0;
    uint64_t res_size = 0;
};
Chan G_chan[MAXS];

inline long fx(std::atomic<uint32_t>& a, int op, uint32_t v, const timespec* ts = nullptr) { // futex, 直接 syscall (op: 128 WAIT_PRIVATE / 129 WAKE_PRIVATE)
    long r;
    register long r10 __asm__("r10") = (long)ts;
    __asm__ volatile("syscall" : "=a"(r) : "0"(202L), "D"(&a), "S"((long)op), "d"((long)v), "r"(r10) : "rcx", "r11", "memory");
    return r;
}
void bump(std::atomic<uint32_t>& a) {
    a.fetch_add(1);
    fx(a, 129, 0x7fffffff);
}
bool dead(Chan& C) { // 未绑定或已取消: native 必须终止 wasm
    uint32_t f = C.flags.load();
    return !(f & F_BOUND) || (f & F_CLOSED);
}
void bind(int s, uint32_t f, int bw_max) { // f: F_UA / F_BACK 模式, F_CONN (绑定前 websocket 已连上), F_CLOSED (请求已取消: 加载时直接失败, 不做 prefill); bw_max: 回退模式的 backward_max_steps
    Chan& C = G_chan[s];
    C.bw_max = bw_max;
    C.st.store(S_IDLE);
    C.stage.store(0);
    C.ld.store(0);
    C.flags.store(F_BOUND | (f & (F_CONN | F_CLOSED | F_UA | F_BACK)));
    bump(C.ev);
}
void unbind(int s) {
    Chan& C = G_chan[s];
    C.flags.store(0);
    bump(C.ev);
    bump(C.wk);
    bump(C.oc);
}
bool close(int s) { // 取消 (只对已绑定的): 唤醒所有等待方; 返回是否已绑定
    Chan& C = G_chan[s];
    uint32_t f = C.flags.load();
    do {
        if (!(f & F_BOUND)) return false;
    } while (!C.flags.compare_exchange_weak(f, f | F_CLOSED));
    bump(C.ev);
    bump(C.wk);
    return true;
}
bool closed(int s) { return (G_chan[s].flags.load() & (F_BOUND | F_CLOSED)) == (F_BOUND | F_CLOSED); }
uint32_t wait(int s, uint32_t last) { // python: 等 ev 不再是 last, 返回新值
    Chan& C = G_chan[s];
    uint32_t e;
    while ((e = C.ev.load()) == last) fx(C.ev, 128, e);
    return e;
}
uint32_t owait(int s, uint32_t last) { // python 输出转发线程: 等 oc 不再是 last, 返回新值
    Chan& C = G_chan[s];
    uint32_t e;
    while ((e = C.oc.load()) == last) fx(C.oc, 128, e);
    return e;
}
uint32_t req(int s, uint64_t* o) { // python: 当前状态 + 请求的 4 个值 (状态先读, native 是先写请求再置 1)
    Chan& C = G_chan[s];
    uint32_t st = C.st.load();
    memcpy(o, C.req, sizeof(C.req));
    return st;
}
int cas(int s, uint32_t a, uint32_t b) { // 成功后唤醒 native: 它在 2 (python 读写中) 时取消了, 要等离开 2 才能放弃
    if (!G_chan[s].st.compare_exchange_strong(a, b)) return 0;
    bump(G_chan[s].wk);
    return 1;
}
void done(int s, int64_t ret, uint64_t size) {
    Chan& C = G_chan[s];
    C.ret = ret, C.res_size = size;
    C.st.store(S_DONE);
    bump(C.wk);
}

} // namespace UserAction

namespace WasmSampler {

const int MAXS = 8; // 槽数上限
const int VOCAB = 248320;

#ifdef QWEN_WAMR

const uint32_t WASM_STACK = 1 << 20; // 每个实例的 wasm 栈 (WAMR exec env)
const int INSN_LIMIT = 2000000000; // 每次调用 (全局构造 / sampler_init / sample) 最多执行的 wasm 指令数, 超过即报错, 防止死循环卡住 decode
const uint32_t POOL_BYTES = 1u << 30; // WAMR 内部分配的内存池, mmap 后按需占用物理内存
const uint64_t OUT_CAP = 4 << 20; // 自定义输出缓冲 (prelude 的 qs_output) 4MB
const uint64_t QUOTA_INIT = 1 << 20, QUOTA_TOK = 2 * (VOCAB + 1000); // 输出额度: sampler_init 1MB, 每 token 2*(词表+1000), 未用完累积
const uint64_t BACK_STORE = 48ull << 30; // 回退模式的输出 store 预留 (virtual, 按需占物理内存)
const uint32_t BACK_CALLS = 1u << 26; // 回退模式的调用次数上限 (offs 表虚拟预留)

struct Job {
    std::atomic<uint32_t> seq{0}, done{0}; // 调用方 seq + 1 提交 (worker 在 seq 上等), worker 做完后 done = seq (调用方在 done 上等)
    int op = 0; // 1: 卸载旧模块并加载新模块 (含 sampler_init), 2: 采样, 3: 卸载
    const uint8_t* wasm = nullptr; // op 1: 只在调用期间有效, worker 会复制
    uint32_t n_wasm = 0;
    const uint8_t* cdata = nullptr; // op 1: custom_data, 复制进线性内存
    uint64_t n_cdata = 0;
    int thinking = 0, tools = 0; // op 1
    const float* logits = nullptr; // op 2: [VOCAB] fp32, 转成 fp16 交给 sample
    int ret = 0; // op 2: sample 的返回值
    bool ok = false; // 是否成功, 失败时 err 是原因
    char err[512] = {};
    char qerr[256] = {}; // 非空 = sample 输出超额被截断: 本 token 照常返回, 引擎在它之后以此报错结束
    uint64_t out_reserve = 0; // op 1: 输出 store 预留字节数 (总额度上限, 由调用方按 max_new 算好)
    uint32_t max_calls = 0; // op 1: offs 项数上限 (init + 每 token 一次)
    // 自定义输出 store: worker 顺序追加 (永不搬移), 读方 (python) 以 n_calls 为发布点随机读, offs[i] = 第 i 次调用 (0 是 sampler_init) 的输出结束偏移
    uint8_t* store = nullptr;
    uint64_t store_cap = 0;
    uint64_t* offs = nullptr;
    uint32_t offs_cap = 0;
    std::atomic<uint32_t> n_calls{0}; // 已完成且输出已入 store 的调用数 (release 发布)
    uint64_t quota = 0; // 剩余输出额度 (只有 worker 访问)
    bool ua = false; // 当前实例是用户交互模式 (加载时通道带 F_UA): 允许 UA 导入, sample 没有指令数上限
    bool back = false; // 当前实例是回退模式 (加载时通道带 F_BACK): 每次输出发布后唤醒 python 转发线程
    std::atomic<uint32_t> kill{0}, in_call{0}, ilk{0}; // 取消请求 (killer 线程处理) / 正在执行用户交互模式的 sample / 保护 in_call 与 inst 的自旋锁 (worker 与 killer 之间)
    // 以下只有 worker 访问
    uint8_t* buf = nullptr;
    size_t buf_cap = 0;
    wasm_module_t mod = nullptr;
    wasm_module_inst_t inst = nullptr;
    wasm_exec_env_t env = nullptr;
    wasm_function_inst_t f_sample = nullptr;
    uint64_t a_logits = 0; // logits 缓冲在线性内存里的偏移 (memory.grow 后 native 地址可能变, 每次重新换算)
    uint64_t a_out = 0, a_outlen = 0; // qs_output / qs_output_len 的偏移
};
Job G_jobs[MAXS];
std::atomic<uint32_t> G_ready{0}; // 0 未启动, 1 可用, 2 初始化失败; 只在 prefill 里 (按 ticket 串行) 启动, 不会并发
char G_init_err[256] = {};

namespace WasmSamplerInternal {

inline long sc(long n, long a1, long a2, long a3, long a4 = 0, long a5 = 0, long a6 = 0) { // raw syscall, 调用方线程里不碰 musl 的 errno
    long r;
    register long r10 __asm__("r10") = a4;
    register long r8 __asm__("r8") = a5;
    register long r9 __asm__("r9") = a6;
    __asm__ volatile("syscall" : "=a"(r) : "0"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9) : "rcx", "r11", "memory");
    return r;
}
inline void fwait(std::atomic<uint32_t>& a, uint32_t old) { sc(202, (long)&a, 128, old, 0); } // FUTEX_WAIT_PRIVATE
inline void fwake(std::atomic<uint32_t>& a) { sc(202, (long)&a, 129, 0x7fffffff); } // FUTEX_WAKE_PRIVATE
inline void* mmap_anon(size_t n) {
    long r = sc(9, 0, (long)n, 3, 0x22, -1, 0); // PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS
    return r < 0 && r > -4096 ? nullptr : (void*)r;
}

// 用户交互的 native 函数 (导入模块 env, 只有用户交互模式的模块能导入; 在该槽的 worker 里执行): 地址都是线性内存偏移, 自己检查范围; 出错用 wasm_runtime_set_exception 终止 wasm
const char* UA_CANCELLED = "请求已取消 (websocket 或 openai 连接已关闭)";

int32_t n_get_user_action(wasm_exec_env_t env, uint32_t a_data, uint64_t n_data, uint32_t a_res, uint64_t cap, uint32_t a_size) {
    wasm_module_inst_t inst = wasm_runtime_get_module_inst(env);
    UserAction::Chan& C = UserAction::G_chan[(intptr_t)wasm_runtime_get_custom_data(inst)];
    if (!C.stage.load()) {
        wasm_runtime_set_exception(inst, "get_user_action 不能在 sampler_init 里调用");
        return -3;
    }
    if (!wasm_runtime_validate_app_addr(inst, a_data, n_data) || !wasm_runtime_validate_app_addr(inst, a_res, cap) || !wasm_runtime_validate_app_addr(inst, a_size, 8)) return -3; // 越界: validate 已设好异常
    if (UserAction::dead(C)) {
        wasm_runtime_set_exception(inst, UA_CANCELLED);
        return -3;
    }
    if (!(C.flags.load() & UserAction::F_CONN)) return -2;
    C.req[0] = (uint64_t)wasm_runtime_addr_app_to_native(inst, a_data), C.req[1] = n_data;
    C.req[2] = (uint64_t)wasm_runtime_addr_app_to_native(inst, a_res), C.req[3] = cap;
    C.st.store(UserAction::S_POSTED);
    UserAction::bump(C.ev);
    while (true) {
        uint32_t w = C.wk.load(), s = C.st.load();
        if (s == UserAction::S_DONE) break;
        if (UserAction::dead(C) && s != UserAction::S_BUSY && C.st.compare_exchange_strong(s, UserAction::S_ABANDON)) { // python 读写线性内存时 (2) 不能放弃, 等它做完
            wasm_runtime_set_exception(inst, UA_CANCELLED);
            return -3;
        }
        UserAction::fx(C.wk, 128, w);
    }
    *(uint64_t*)wasm_runtime_addr_app_to_native(inst, a_size) = C.res_size;
    int32_t r = (int32_t)C.ret;
    C.st.store(UserAction::S_IDLE);
    return r;
}

uint64_t n_time_us(wasm_exec_env_t) {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

void n_sleep_us(wasm_exec_env_t env, uint64_t us) {
    wasm_module_inst_t inst = wasm_runtime_get_module_inst(env);
    UserAction::Chan& C = UserAction::G_chan[(intptr_t)wasm_runtime_get_custom_data(inst)];
    if (!C.stage.load()) {
        wasm_runtime_set_exception(inst, "qs_sleep_us 不能在 sampler_init 里调用");
        return;
    }
    uint64_t ddl = n_time_us(env) + (us < (1ull << 50) ? us : (1ull << 50)); // 上限约 35 年, 防溢出
    while (true) {
        uint32_t w = C.wk.load();
        if (UserAction::dead(C)) {
            wasm_runtime_set_exception(inst, UA_CANCELLED);
            return;
        }
        uint64_t now = n_time_us(env);
        if (now >= ddl) return;
        timespec ts = {(time_t)((ddl - now) / 1000000), (long)((ddl - now) % 1000000 * 1000)}; // 相对超时; 取消时 wk 变化提前醒
        UserAction::fx(C.wk, 128, w, &ts);
    }
}

NativeSymbol G_ua_syms[] = {
    {"get_user_action", (void*)n_get_user_action, "(iIiIi)i", nullptr},
    {"qs_time_us", (void*)n_time_us, "()I", nullptr},
    {"qs_sleep_us", (void*)n_sleep_us, "(I)", nullptr},
};
std::atomic<uint32_t> G_kill_ev{0}; // interrupt 提交取消时 +1, killer 线程在上面等

void unload(Job& J) {
    if (J.env) wasm_runtime_destroy_exec_env(J.env);
    if (J.inst) wasm_runtime_deinstantiate(J.inst);
    if (J.mod) wasm_runtime_unload(J.mod);
    J.env = nullptr, J.inst = nullptr, J.mod = nullptr, J.f_sample = nullptr;
}

bool call(Job& J, wasm_function_inst_t f, int n_args, wasm_val_t* args, wasm_val_t* res, const char* what, int limit = INSN_LIMIT) { // 结果最多 1 个 (res 为空表示没有返回值); limit -1 不限指令数
    wasm_runtime_set_instruction_count_limit(J.env, limit);
    if (wasm_runtime_call_wasm_a(J.env, f, res ? 1 : 0, res, n_args, args)) return true;
    const char* e = wasm_runtime_get_exception(J.inst);
    snprintf(J.err, sizeof(J.err), "%s 执行出错: %s", what, e ? e : "未知错误");
    wasm_runtime_clear_exception(J.inst);
    return false;
}

wasm_function_inst_t func(Job& J, const char* name) {
    wasm_function_inst_t f = wasm_runtime_lookup_function(J.inst, name);
    if (!f) snprintf(J.err, sizeof(J.err), "模块缺少导出函数 %s", name);
    return f;
}

bool check_addr(Job& J, uint64_t a, uint64_t bytes, const char* what) { // 整个缓冲区都要在线性内存内
    if (wasm_runtime_validate_app_addr(J.inst, a, bytes)) return true;
    wasm_runtime_clear_exception(J.inst);
    snprintf(J.err, sizeof(J.err), "%s 的地址 %llu (%llu 字节) 不在线性内存内", what, (unsigned long long)a, (unsigned long long)bytes);
    return false;
}

bool collect_out(Job& J, const char* what, bool is_init) { // 调用结束后收取自定义输出: 读 qs_output_len, 额度检查, 拷进 store 并发布
    if (!check_addr(J, J.a_outlen, 4, "qs_output_len")) return false;
    int32_t len = *(int32_t*)wasm_runtime_addr_app_to_native(J.inst, J.a_outlen);
    if (len < 0) {
        snprintf(J.err, sizeof(J.err), "%s 把输出长度写成了负数 (%d), 输出不合法", what, len);
        return false;
    }
    if ((uint64_t)len > OUT_CAP) { // 超过缓冲本身: 输出不合法 (与负数同类), 该次调用直接失败
        snprintf(J.err, sizeof(J.err), "%s 输出 %d 字节, 超过 4MB 缓冲 (%llu), 输出不合法", what, len, (unsigned long long)OUT_CAP);
        return false;
    }
    uint64_t wr = len;
    if ((uint64_t)len > J.quota) { // 超额度: init 直接失败; sample 截断到剩余额度, 本 token 照常返回, 之后由引擎报错结束
        if (is_init) {
            snprintf(J.err, sizeof(J.err), "%s 输出 %d 字节, 超过剩余额度 %llu", what, len, (unsigned long long)J.quota);
            return false;
        }
        snprintf(J.qerr, sizeof(J.qerr), "%s 输出 %d 字节, 超过剩余额度 %llu, 输出已截断, 生成结束", what, len, (unsigned long long)J.quota);
        wr = J.quota;
    }
    uint32_t n = J.n_calls.load(std::memory_order_relaxed);
    uint64_t start = n ? J.offs[n - 1] : 0;
    if (n >= J.offs_cap || start + wr > J.store_cap) { // 额度总和 = store 预留, 正常到不了这里
        snprintf(J.err, sizeof(J.err), "%s 输出 store 已满 (调用 %u, 偏移 %llu)", what, n, (unsigned long long)start);
        return false;
    }
    if (wr) {
        if (!check_addr(J, J.a_out, wr, "qs_output")) return false;
        memcpy(J.store + start, wasm_runtime_addr_app_to_native(J.inst, J.a_out), wr);
    }
    J.offs[n] = start + wr;
    J.quota -= wr;
    J.n_calls.store(n + 1, std::memory_order_release);
    if (J.back) UserAction::bump(UserAction::G_chan[&J - G_jobs].oc);
    return true;
}

bool load(Job& J) {
    unload(J);
    if (J.store_cap < J.out_reserve || J.offs_cap < J.max_calls) { // store 复用, 不够才重映射 (匿名 mmap 按需占物理内存)
        if (J.store) sc(11, (long)J.store, (long)J.store_cap, 0);
        if (J.offs) sc(11, (long)J.offs, (long)J.offs_cap * 8, 0);
        J.store_cap = (J.out_reserve + 4095) & ~(uint64_t)4095;
        J.offs_cap = J.max_calls;
        J.store = (uint8_t*)mmap_anon(J.store_cap);
        J.offs = (uint64_t*)mmap_anon(((uint64_t)J.offs_cap * 8 + 4095) & ~(uint64_t)4095);
        if (!J.store || !J.offs) {
            J.store_cap = 0, J.offs_cap = 0;
            snprintf(J.err, sizeof(J.err), "输出 store 预留 %llu 字节失败", (unsigned long long)J.out_reserve);
            return false;
        }
    }
    J.n_calls.store(0, std::memory_order_relaxed);
    UserAction::G_chan[&J - G_jobs].ld.store(1); // store 已重置, 之后的输出属于本次绑定
    J.quota = QUOTA_INIT;
    J.qerr[0] = 0;
    if (J.buf_cap < J.n_wasm) {
        if (J.buf) sc(11, (long)J.buf, (long)J.buf_cap, 0);
        J.buf_cap = (J.n_wasm + 4095) & ~(size_t)4095;
        J.buf = (uint8_t*)mmap_anon(J.buf_cap);
        if (!J.buf) {
            J.buf_cap = 0;
            snprintf(J.err, sizeof(J.err), "分配 %u 字节失败", J.n_wasm);
            return false;
        }
    }
    memcpy(J.buf, J.wasm, J.n_wasm); // WAMR 要求模块存续期间 buffer 一直有效
    J.mod = wasm_runtime_load(J.buf, J.n_wasm, J.err, sizeof(J.err));
    if (!J.mod) return false;
    int sq = (int)(&J - G_jobs);
    uint32_t fl = UserAction::G_chan[sq].flags.load();
    J.ua = fl & UserAction::F_UA, J.back = fl & UserAction::F_BACK;
    if ((fl & UserAction::F_BOUND) && UserAction::dead(UserAction::G_chan[sq])) { // 用户交互 / 回退的请求已取消: 不再初始化, 也不做 prefill
        snprintf(J.err, sizeof(J.err), "%s", UA_CANCELLED);
        return false;
    }
    int n_imp = wasm_runtime_get_import_count(J.mod);
    for (int k = 0; k < n_imp; k++) { // 用户交互模式只允许 G_ua_syms 里的函数, 否则不允许任何导入
        wasm_import_t imp;
        wasm_runtime_get_import_type(J.mod, k, &imp);
        bool ok = J.ua && imp.kind == WASM_IMPORT_EXPORT_KIND_FUNC && !strcmp(imp.module_name, "env");
        int j = 0;
        while (ok && j < 3 && strcmp(imp.name, G_ua_syms[j].symbol)) j++;
        if (ok && j < 3) continue;
        if (J.ua) snprintf(J.err, sizeof(J.err), "模块有不允许的导入 %s.%s (用户交互模式只允许 get_user_action / qs_time_us / qs_sleep_us)", imp.module_name, imp.name);
        else snprintf(J.err, sizeof(J.err), "模块有 %d 个导入 (第一个 %s.%s), 不允许调用任何外部函数", n_imp, imp.module_name, imp.name);
        return false;
    }
    J.inst = wasm_runtime_instantiate(J.mod, WASM_STACK, 0, J.err, sizeof(J.err));
    if (!J.inst) return false;
    wasm_runtime_set_custom_data(J.inst, (void*)(intptr_t)sq); // native 函数据此找到通道
    J.env = wasm_runtime_create_exec_env(J.inst, WASM_STACK);
    if (!J.env) {
        snprintf(J.err, sizeof(J.err), "创建 exec env 失败");
        return false;
    }
    wasm_function_inst_t f_start = wasm_runtime_lookup_function(J.inst, "_initialize"); // reactor 模块: 全局构造函数
    if (f_start && !call(J, f_start, 0, nullptr, nullptr, "全局构造 (_initialize)")) return false;
    wasm_function_inst_t f_ptr = func(J, "qs_logits_ptr"), f_alloc = func(J, "qs_alloc"), f_init = func(J, "qs_init");
    wasm_function_inst_t f_out = func(J, "qs_output_ptr"), f_outlen = func(J, "qs_output_len_ptr");
    J.f_sample = func(J, "qs_sample");
    if (!f_ptr || !f_alloc || !f_init || !f_out || !f_outlen || !J.f_sample) return false;
    wasm_val_t r[1], a[4];
    if (!call(J, f_ptr, 0, nullptr, r, "qs_logits_ptr")) return false;
    J.a_logits = (uint32_t)r[0].of.i32;
    if (!check_addr(J, J.a_logits, (uint64_t)VOCAB * 4, "logits 缓冲")) return false;
    if (!call(J, f_out, 0, nullptr, r, "qs_output_ptr")) return false;
    J.a_out = (uint32_t)r[0].of.i32;
    if (!check_addr(J, J.a_out, OUT_CAP, "qs_output 缓冲")) return false;
    if (!call(J, f_outlen, 0, nullptr, r, "qs_output_len_ptr")) return false;
    J.a_outlen = (uint32_t)r[0].of.i32;
    if (!check_addr(J, J.a_outlen, 4, "qs_output_len")) return false;
    uint32_t a_data = 0;
    if (J.n_cdata) {
        if (J.n_cdata > 0x7fffffff) {
            snprintf(J.err, sizeof(J.err), "custom_data %llu 字节, 超过 wasm32 能放下的大小", (unsigned long long)J.n_cdata);
            return false;
        }
        a[0].kind = WASM_I32, a[0].of.i32 = (int32_t)J.n_cdata;
        if (!call(J, f_alloc, 1, a, r, "qs_alloc")) return false;
        a_data = (uint32_t)r[0].of.i32;
        if (!a_data) {
            snprintf(J.err, sizeof(J.err), "线性内存放不下 custom_data (%llu 字节)", (unsigned long long)J.n_cdata);
            return false;
        }
        if (!check_addr(J, a_data, J.n_cdata, "custom_data")) return false;
        memcpy(wasm_runtime_addr_app_to_native(J.inst, a_data), J.cdata, J.n_cdata);
    }
    a[0].kind = WASM_I32, a[0].of.i32 = J.thinking;
    a[1].kind = WASM_I32, a[1].of.i32 = J.tools;
    a[2].kind = WASM_I32, a[2].of.i32 = (int32_t)a_data; // 没有 custom_data 时为 0 (nullptr)
    a[3].kind = WASM_I64, a[3].of.i64 = (int64_t)J.n_cdata;
    if (!call(J, f_init, 4, a, nullptr, "sampler_init")) return false;
    return collect_out(J, "sampler_init", true);
}

bool sample(Job& J) {
    if (!J.f_sample) {
        snprintf(J.err, sizeof(J.err), "没有加载采样模块");
        return false;
    }
    if (!check_addr(J, J.a_logits, (uint64_t)VOCAB * 4, "logits 缓冲")) return false;
    memcpy(wasm_runtime_addr_app_to_native(J.inst, J.a_logits), J.logits, (uint64_t)VOCAB * 4); // f32 原样给 wasm; 用户代码可能 memory.grow, 每次重新换算地址
    J.quota += QUOTA_TOK; // 本 token 的输出额度 (未用完的累积)
    wasm_val_t r[1];
    if (J.ua) { // 用户交互模式: 没有指令数上限, 取消时由 killer 线程 terminate 打断
        UserAction::Chan& C = UserAction::G_chan[&J - G_jobs];
        C.stage.store(1);
        while (J.ilk.exchange(1)) {}
        J.in_call.store(1);
        J.ilk.store(0);
        bool ok = !UserAction::dead(C) && call(J, J.f_sample, 0, nullptr, r, "sample", -1); // 置 in_call 之后再看是否已取消, 与 killer 不会互相错过
        while (J.ilk.exchange(1)) {}
        J.in_call.store(0);
        J.ilk.store(0);
        if (!ok && UserAction::dead(C)) snprintf(J.err, sizeof(J.err), "%s", UA_CANCELLED);
        if (!ok) return false;
    } else if (!call(J, J.f_sample, 0, nullptr, r, "sample")) return false;
    J.ret = r[0].of.i32;
    return collect_out(J, "sample", false);
}

void* worker_main(void* arg) { // 槽 (intptr_t)arg 的 worker; 槽 0 的 worker 负责初始化 WAMR, 其余等它
    Job& J = G_jobs[(intptr_t)arg];
    if (!arg) {
        RuntimeInitArgs args;
        memset(&args, 0, sizeof(args));
        void* pool = mmap_anon(POOL_BYTES);
        args.mem_alloc_type = Alloc_With_Pool;
        args.mem_alloc_option.pool.heap_buf = pool;
        args.mem_alloc_option.pool.heap_size = POOL_BYTES;
        args.running_mode = Mode_Interp;
        bool ok = pool && wasm_runtime_full_init(&args) && wasm_runtime_register_natives("env", G_ua_syms, sizeof(G_ua_syms) / sizeof(G_ua_syms[0]));
        if (ok) wasm_runtime_set_log_level(WASM_LOG_LEVEL_ERROR);
        else snprintf(G_init_err, sizeof(G_init_err), "WAMR 初始化失败");
        G_ready.store(ok ? 1 : 2);
        fwake(G_ready);
    }
    for (uint32_t r; (r = G_ready.load()) == 0;) fwait(G_ready, r);
    if (G_ready.load() != 1) return nullptr;
    while (true) {
        uint32_t s = J.seq.load();
        if (s == J.done.load()) {
            fwait(J.seq, s);
            continue;
        }
        J.err[0] = 0;
        if (J.op == 1) J.ok = load(J);
        else if (J.op == 2) J.ok = sample(J);
        else unload(J), J.ok = true;
        if (J.op == 1 && !J.ok) unload(J);
        J.done.store(s);
        fwake(J.done);
    }
}

void* killer_main(void*) { // 用户交互的取消: interrupt (python 线程) 只置标志, 这里 (musl 线程, 可以调用 WAMR) 对正在执行的 sample 调 wasm_runtime_terminate
    while (true) {
        uint32_t e = G_kill_ev.load();
        for (int j = 0; j < MAXS; j++) {
            Job& J = G_jobs[j];
            if (!J.kill.exchange(0)) continue;
            while (J.ilk.exchange(1)) {}
            if (J.in_call.load()) wasm_runtime_terminate(J.inst); // in_call 期间 inst 不会被卸载
            J.ilk.store(0);
        }
        fwait(G_kill_ev, e);
    }
}

bool start() { // 第一次加载时调用: 启动每个槽的 worker 和 killer 线程, 等 WAMR 初始化完成
    if (G_ready.load()) return G_ready.load() == 1;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 16 << 20); // WAMR 解释器按 native 栈边界检查栈溢出, musl 默认线程栈只有 128KB
    for (intptr_t i = 0; i <= MAXS; i++) { // 最后一个是 killer
        pthread_t th;
        if (pthread_create(&th, &at, i < MAXS ? worker_main : killer_main, (void*)i)) {
            snprintf(G_init_err, sizeof(G_init_err), "wasm 采样线程创建失败");
            G_ready.store(2);
            fwake(G_ready);
            break;
        }
        pthread_detach(th);
    }
    for (uint32_t r; !(r = G_ready.load());) fwait(G_ready, r);
    if (G_ready.load() == 1) fprintf(stderr, "✅ wasm 自定义采样运行时 (WAMR) 已启动, %d 个线程\n", MAXS);
    else fprintf(stderr, "❌ %s, 自定义采样不可用\n", G_init_err);
    return G_ready.load() == 1;
}

void post(int sq, int op) { // 在调用方线程里提交任务, 不等
    Job& J = G_jobs[sq];
    J.op = op;
    J.seq.store(J.seq.load() + 1);
    fwake(J.seq);
}

bool wait(int sq) { // 等槽 sq 最近一次提交的任务做完
    Job& J = G_jobs[sq];
    for (uint32_t d; (d = J.done.load()) != J.seq.load();) fwait(J.done, d);
    return J.ok;
}

} // namespace WasmSamplerInternal

bool load(int sq, const uint8_t* wasm, uint32_t n, const uint8_t* cdata, uint64_t n_cdata, bool thinking, bool tools, int max_new) { // 新实例 + sampler_init; 失败时 error(sq) 是原因; max_new 决定输出 store 的预留 (总额度上限)
    Job& J = G_jobs[sq];
    if (!WasmSamplerInternal::start()) {
        snprintf(J.err, sizeof(J.err), "wasm 运行时不可用: %s", G_init_err);
        return false;
    }
    J.wasm = wasm, J.n_wasm = n, J.cdata = cdata, J.n_cdata = n_cdata, J.thinking = thinking, J.tools = tools;
    J.out_reserve = QUOTA_INIT + ((uint64_t)max_new + 2) * QUOTA_TOK;
    J.max_calls = (uint32_t)max_new + 4;
    if (UserAction::G_chan[sq].flags.load() & UserAction::F_BACK) { // 回退模式调用次数不定 (多于 token 数): 按上限预留 (virtual)
        J.out_reserve = std::max(J.out_reserve, BACK_STORE);
        J.max_calls = BACK_CALLS;
    }
    WasmSamplerInternal::post(sq, 1);
    return WasmSamplerInternal::wait(sq);
}

int64_t out_get(int sq, uint32_t idx, uint8_t* dst) { // 第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token) 的自定义输出: 返回字节数并拷到 dst (容量至少 4MB), 还没有返回 -1
    Job& J = G_jobs[sq];
    if (idx >= J.n_calls.load(std::memory_order_acquire)) return -1;
    uint64_t s = idx ? J.offs[idx - 1] : 0, e = J.offs[idx];
    if (dst && e > s) memcpy(dst, J.store + s, e - s);
    return (int64_t)(e - s);
}

const char* pending_error(int sq) { // 最近一次 sample 输出被截断的待报错误 (该 token 已照常返回), 没有返回 nullptr
    return G_jobs[sq].qerr[0] ? G_jobs[sq].qerr : nullptr;
}

void sample_post(int sq, const float* logits) { // 提交采样, 不等 (logits 在 sample_wait 返回前保持不变)
    G_jobs[sq].logits = logits;
    WasmSamplerInternal::post(sq, 2);
}

bool sample_wait(int sq, int& tok) { // tok: sample 的返回值 (未检查是否合法, 回退模式下负数表示回退); 失败时 error(sq) 是原因
    bool ok = WasmSamplerInternal::wait(sq);
    tok = G_jobs[sq].ret;
    return ok;
}

void unload(int sq) {
    if (G_ready.load() != 1) return;
    WasmSamplerInternal::post(sq, 3);
    WasmSamplerInternal::wait(sq);
}

void interrupt(int sq) { // 用户交互的请求取消 (python 线程调用): 让 killer 线程打断槽 sq 正在执行的 sample (纯计算死循环也能停下), 没有在执行则什么都不做
    if (G_ready.load() != 1) return;
    G_jobs[sq].kill.store(1);
    WasmSamplerInternal::G_kill_ev.fetch_add(1);
    WasmSamplerInternal::fwake(WasmSamplerInternal::G_kill_ev);
}

const char* error(int sq) { return G_jobs[sq].err; }

#else // 编译时没有 WAMR: 接口照常存在, 只有真正加载时报错

char G_err[MAXS][128];

bool load(int sq, const uint8_t*, uint32_t, const uint8_t*, uint64_t, bool, bool, int) {
    snprintf(G_err[sq], sizeof(G_err[sq]), "本 so 编译时没有 WAMR (未设置 WAMR_DIR), 不支持自定义采样");
    return false;
}
int64_t out_get(int, uint32_t, uint8_t*) { return -1; }
const char* pending_error(int) { return nullptr; }
void sample_post(int, const float*) {}
bool sample_wait(int sq, int& tok) {
    tok = -1;
    snprintf(G_err[sq], sizeof(G_err[sq]), "本 so 编译时没有 WAMR, 不支持自定义采样");
    return false;
}
void unload(int) {}
void interrupt(int) {}
const char* error(int sq) { return G_err[sq]; }

#endif

} // namespace WasmSampler

} // namespace

#endif
