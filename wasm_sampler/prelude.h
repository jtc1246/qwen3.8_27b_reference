// 自定义采样 (wasm) 的预置头文件: 服务端编译用户代码时用 -include 强制包含在最前面, 用户只需实现 sampler_init 和 sample
// 用户代码由 wasi-sdk 编译成 wasm32, 不允许任何导入 (不能调用 printf 等需要 WASI 的函数), 在服务端 WAMR 解释器里运行
// 每个请求一个新实例: 先调用一次 sampler_init, 之后每生成一个 token 调用一次 sample; 全局变量在一个请求内保持, 不跨请求
#ifndef QS_PRELUDE_H
#define QS_PRELUDE_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <new>

// libc++ 的断言失败 / operator new 默认实现会经 fprintf(stderr) 引入 WASI 导入, 这里替换成直接 trap (运行时报 unreachable)
namespace std { inline namespace _LIBCPP_ABI_NAMESPACE { // 不用 _LIBCPP_BEGIN_NAMESPACE_STD: 它会给函数加 abi_tag / hidden, 与 <__verbose_abort> 里的声明不一致
[[noreturn]] _LIBCPP_OVERRIDABLE_FUNC_VIS void __libcpp_verbose_abort(const char*, ...) noexcept { __builtin_trap(); }
} }
void* operator new(size_t n) {
    void* p = malloc(n ? n : 1);
    if (!p) __builtin_trap();
    return p;
}
void* operator new[](size_t n) { return operator new(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept { return malloc(n ? n : 1); }
void* operator new[](size_t n, const std::nothrow_t&) noexcept { return malloc(n ? n : 1); }
void* operator new(size_t n, std::align_val_t a) {
    void* p = aligned_alloc((size_t)a, (n + (size_t)a - 1) / (size_t)a * (size_t)a + (size_t)a * !n); // aligned_alloc 要求大小是对齐的整数倍
    if (!p) __builtin_trap();
    return p;
}
void* operator new[](size_t n, std::align_val_t a) { return operator new(n, a); }
void operator delete(void* p) noexcept { free(p); }
void operator delete[](void* p) noexcept { free(p); }
void operator delete(void* p, size_t) noexcept { free(p); }
void operator delete[](void* p, size_t) noexcept { free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { free(p); }

const int QS_VOCAB = 248320; // logits 个数, 含控制 token 和输出层填充位
const int QS_N_TEXT = 248044; // 普通文本 token 是 [0, QS_N_TEXT)
const int QS_IM_END = 248046, QS_THINK_END = 248069;
const int QS_TOOL_CALL = 248058, QS_TOOL_CALL_END = 248059, QS_NL = 198; // 函数调用的结构 token 和调用间的单换行 token (is_tool_call_mode 时按状态机可返回)

// 返回值的合法性 (服务端检查, 不合法则请求报错): 普通文本; 思考中 (thinking 模式且还没返回过 QS_THINK_END) 是 QS_THINK_END (结束思考), 否则是 QS_IM_END (结束本次生成); 思考中不能直接返回 QS_IM_END, 其余控制 token (包括 endoftext 248044) 都不允许
// is_tool_call_mode 时思考结束后还按工具调用状态机放行结构 token (集合见 QsToolState::allowed), 状态由用户自己跟踪 (每返回一个 token 后 update); 违反集合的返回值会让整个请求报错结束
// 何时结束思考、何时结束生成完全由用户决定, 没有额外的结束信号; 不返回结束 token 就一直生成到上下文用完
inline bool qs_allowed(int id, bool in_thinking) { return (id >= 0 && id < QS_N_TEXT) || id == (in_thinking ? QS_THINK_END : QS_IM_END); } // 非工具调用模式的合法集合
struct QsToolState { // 工具调用模式的状态机 (与服务端一致)
    int s = 0; // 0 正常, 1 调用内, 2 刚出 </tool_call>, 3 刚出换行
    void update(int t) {
        if (t == QS_TOOL_CALL) s = 1;
        else if (t == QS_TOOL_CALL_END) s = 2;
        else if (s == 2) s = t == QS_NL ? 3 : 0;
    }
    bool allowed(int id, bool in_thinking) const { // 当前可返回的集合 (思考中时结构状态必为 0)
        if (in_thinking) return (id >= 0 && id < QS_N_TEXT) || id == QS_THINK_END;
        bool text = id >= 0 && id < QS_N_TEXT;
        if (s == 0) return text || id == QS_IM_END || id == QS_TOOL_CALL;
        if (s == 1) return text || id == QS_TOOL_CALL_END; // 调用内: 不能 im_end
        if (s == 2) return id == QS_IM_END || id == QS_NL; // 结束, 或换行后开下一个调用
        return id == QS_TOOL_CALL;
    }
};
inline float qs_half_to_float(uint16_t h) { // IEEE fp16 -> float (含非规格化数、inf、nan)
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 31) f = s | 0x7f800000 | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else {
        for (e = 113; !(m & 0x400); e--) m <<= 1; // 非规格化数: 规格化后指数相应减小
        f = s | (e << 23) | ((m & 0x3ff) << 13);
    }
    return __builtin_bit_cast(float, f);
}

const int QS_OUT_CAP = 4 << 20; // 自定义输出缓冲 4MB (额度之外的硬上限)

// 用户实现:
// sampler_init: 每个请求开始时调用一次; is_thinking_mode: 本次是否开了 thinking (生成从思考中开始); is_tool_call_mode: 本次是否允许函数调用 (请求带 tools); custom_data: 请求的 sampler_data (base64 解码后), 没有时为 nullptr / 0, 整个请求内有效
// sample: 每步调用一次, data 是本步的 QS_VOCAB 个 logits (float32 原始输出, 小端), 返回本步的 token
// out / out_len: 自定义输出 (二进制, 服务端 base64 返回给客户端): 往 out 写数据并把字节数写进 out_len (每次调用前被清零, 不写就是没有输出)
// 额度: sampler_init 1MB, 之后每个 token 2*(QS_VOCAB+1000) 字节, 没用完的累积; 单次写入超过剩余额度或 4MB 缓冲, 本请求报错
void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len);
int sample(void* data, void* out, int& out_len);

#ifdef QS_USER_ACTION // 只有请求的 sample_options.enable_user_action 为 true 时服务端才定义它 (否则用到下面的函数编译失败); 此时 sample 没有指令数上限
// 用户交互: 把 data 发给客户端 (websocket 消息 request_user_action), 阻塞到从接收队列取到客户端的一条消息 (user_response), 写进 result; 只能在 sample 里调用 (sampler_init 里调用请求报错)
// 返回 0: 成功, result_size = 消息字节数; -1: 消息比 result_buf_size 大, 这条消息被丢弃 (已从队列拿掉), result_size = 它的字节数 (本次的 data 已经发出); -2: 客户端还没连上 websocket, 什么都没发
// 客户端的消息按到达顺序排队, 可以提前发, 不按 id 匹配; 没有超时; 任何一个连接断开 (客户端关闭、连接出错、发送出错) 则整个请求取消, 服务端关闭另一个连接 (正在阻塞的调用不再返回, wasm 直接终止)
// 阻塞期间该槽的 decode 停住, 其它槽和后面的 prefill 也一起等
__attribute__((import_module("env"), import_name("get_user_action"))) int get_user_action(void* data, uint64_t data_len, void* result, uint64_t result_buf_size, uint64_t& result_size);
__attribute__((import_module("env"), import_name("qs_time_us"))) uint64_t qs_time_us(); // 单调时钟 (微秒), 任何时候可用
__attribute__((import_module("env"), import_name("qs_sleep_us"))) void qs_sleep_us(uint64_t us); // 睡眠, 只能在 sample 里调用; 请求取消时 wasm 直接终止
#endif

float qs_logits[QS_VOCAB];
uint8_t qs_output[QS_OUT_CAP];
int qs_output_len;

extern "C" {
__attribute__((export_name("qs_logits_ptr"))) float* qs_logits_ptr() { return qs_logits; }
__attribute__((export_name("qs_output_ptr"))) uint8_t* qs_output_ptr() { return qs_output; }
__attribute__((export_name("qs_output_len_ptr"))) int* qs_output_len_ptr() { return &qs_output_len; }
__attribute__((export_name("qs_alloc"))) void* qs_alloc(uint32_t n) { return malloc(n); } // 服务端用它在线性内存里放 custom_data
__attribute__((export_name("qs_init"))) void qs_init(int thinking, int tool_call, void* p, uint64_t n) {
    qs_output_len = 0; // 每次调用前清零, 不残留上一次的
    sampler_init(thinking != 0, tool_call != 0, p, n, qs_output, qs_output_len);
}
__attribute__((export_name("qs_sample"))) int qs_sample() {
    qs_output_len = 0;
    return sample(qs_logits, qs_output, qs_output_len);
}
}

#endif
