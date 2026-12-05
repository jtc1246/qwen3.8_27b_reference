// 样例: 每步输出全词表 softmax 概率 (fp16) + 调试文本, init 输出调试文本; 采样是合法集合内的贪心
// 每步输出 = QS_VOCAB*2 字节概率 + 调试串, 恰好在每 token 额度 2*(QS_VOCAB+1000) 内
#include <cmath>
#include <cstring>

bool G_think = false;
int G_step = 0, G_limit = 8; // custom_data 前 4 字节 (小端) 是步数上限, 到达后强制结束
float G_p[QS_VOCAB];

int aps(char* d, int o, const char* s) { int n = (int)strlen(s); memcpy(d + o, s, n); return o + n; } // 追加字符串 (snprintf 会引入 WASI 导入, 手写)
int api(char* d, int o, long long v) {
    char t[24];
    int n = 0;
    if (v < 0) d[o++] = '-', v = -v;
    do t[n++] = (char)('0' + v % 10), v /= 10; while (v);
    while (n) d[o++] = t[--n];
    return o;
}
int apf6(char* d, int o, float f) { // 定点 6 位小数 (f 在 [0,1])
    long long u = (long long)(f * 1e6f + 0.5f);
    o = api(d, o, u / 1000000);
    d[o++] = '.';
    for (int p = 100000; p; p /= 10) d[o++] = (char)('0' + u / p % 10);
    return o;
}

uint16_t f2h(float f) { // float -> fp16 (RNE, 概率都在 [0,1], 不处理 inf/nan)
    uint32_t b = __builtin_bit_cast(uint32_t, f), s = (b >> 16) & 0x8000;
    int e = (int)((b >> 23) & 0xff) - 127 + 15;
    uint32_t m = b & 0x7fffff;
    if (e <= 0) { // 次正规/下溢: 规格化尾数右移
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        int sh = 14 - e;
        uint32_t r = (m >> sh) + ((m >> (sh - 1)) & 1); // 简化的就近舍入
        return (uint16_t)(s | r);
    }
    uint32_t r = (m >> 13) + ((m >> 12) & 1);
    return (uint16_t)(s | (e << 10) | r); // r 进位恰好进指数位, 对概率值安全
}

void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_think = is_thinking_mode;
    if (custom_data_len >= 4) memcpy(&G_limit, custom_data, 4);
    char* d = (char*)out;
    int o = aps(d, 0, "init: thinking=");
    o = api(d, o, (int)is_thinking_mode);
    o = aps(d, o, " data_len=");
    out_len = api(d, o, (long long)custom_data_len);
}

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    float mx = -1e30f;
    for (int i = 0; i < QS_VOCAB; i++) {
        G_p[i] = h[i];
        if (G_p[i] > mx) mx = G_p[i];
    }
    double sum = 0;
    for (int i = 0; i < QS_VOCAB; i++) {
        G_p[i] = expf(G_p[i] - mx);
        sum += G_p[i];
    }
    int best = -1;
    float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) {
        if (!qs_allowed(i, G_think)) continue;
        if (best < 0 || G_p[i] > bv) best = i, bv = G_p[i];
    }
    if (G_step + 1 >= G_limit) { // 到步数上限: 先结束思考再结束生成
        best = G_think ? QS_THINK_END : QS_IM_END;
        bv = G_p[best];
    }
    uint16_t* po = (uint16_t*)out;
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < QS_VOCAB; i++) po[i] = f2h(G_p[i] * inv); // 全词表概率 fp16
    char* d = (char*)out + QS_VOCAB * 2;
    int o = aps(d, 0, "|step=");
    o = api(d, o, G_step);
    o = aps(d, o, " tok=");
    o = api(d, o, best);
    o = aps(d, o, " p=");
    o = apf6(d, o, bv * inv);
    out_len = QS_VOCAB * 2 + o;
    G_step++;
    if (best == QS_THINK_END) G_think = false;
    return best;
}
