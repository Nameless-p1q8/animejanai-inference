// vk/kernels.cpp — see kernels.h. Module names must match src/vk/shaders/shaders.txt.
#include "vk/kernels.h"

#include <cmath>
#include <cstring>

#include "native/pack.h"
#include "vk/spirv.h"

namespace ajivk {
namespace {

bool fail(std::string *why, const std::string &m)
{
    if (why) *why = m;
    return false;
}

// cm16 tiles: (subgroups, rows per subgroup); sg16 tiles: rows (one per subgroup).
// AMD RDNA3/4 reports 32 KiB max shared memory (TH=8 fits every channel width; 32-channel body
// convs also fit TH=16 w8r2 in 25.9 KiB to halve vertical halo over-read) and uses column-major B.
const int kCmTile[kConvVariants][2] = {{8, 2}, {4, 4}};
const int kCmCbTile[kConvVariants][2] = {{4, 2}, {8, 1}};
const int kCmCb32Tile[kConvVariants][2] = {{4, 2}, {8, 2}};
const int kSgRows[kConvVariants] = {8, 4};

// Shared memory of a conv3x3 module (conv_common.glsl): max(halo, staging + extra).
uint32_t conv_shared(const ConvKey &k, int th, int extra_uvec4)
{
    const int halo = (th + 2) * 18 * (k.cinp + 8) / 8, stage = th * 16 * (k.coutp + 8) / 8 + extra_uvec4;
    return (uint32_t)(halo > stage ? halo : stage) * 16;
}

bool finish(const Device &dev, Dispatch *d, std::string *why)
{
    if (!spirv_find(d->module.c_str())) return fail(why, "no kernel " + d->module + " in this build");
    if (d->shared_bytes > dev.info().max_shared)
        return fail(why, d->module + " needs " + std::to_string(d->shared_bytes) + " bytes of shared memory");
    if (d->threads > dev.info().max_invocations)
        return fail(why, d->module + " needs workgroups of " + std::to_string(d->threads) + " invocations");
    return true;
}

}  // namespace

const char *conv_variant_name(Family f, int v)
{
    static const char *cm[kConvVariants] = {"8 subgroups x 2 rows", "4 subgroups x 4 rows"};
    static const char *sg[kConvVariants] = {"8 rows", "4 rows"};
    if (v < 0 || v >= kConvVariants) return "";
    return f == Family::CM16 ? cm[v] : f == Family::SG16 || f == Family::PLAIN ? sg[v] : "";
}

bool conv_dispatch(const Device &dev, const ConvKey &k, int v, Dispatch *d, std::string *why)
{
    if (v < 0 || v >= kConvVariants) return fail(why, "no such variant");
    *d = Dispatch{};
    const std::string ops = "_i" + std::to_string(k.cinp) + "_o" + std::to_string(k.coutp) + "_n" + std::to_string(k.in) + "a" +
                            std::to_string(k.act) + "g" + std::to_string(k.gate) + "o" + std::to_string(k.out);
    switch (dev.family()) {
    case Family::CM16: {
        const bool cb = dev.info().cm16_col_b;
        const bool cb32 = cb && k.cinp == 32 && k.coutp == 32 && k.in == 0 && k.out == 0;
        const auto &tbl = cb32 ? kCmCb32Tile : (cb ? kCmCbTile : kCmTile);
        const int warps = tbl[v][0], wr = tbl[v][1];
        d->module = "c3_cm16" + ops + (cb ? "_cb_w" : "_w") + std::to_string(warps) + "r" + std::to_string(wr);
        d->subgroup = 32;
        d->local_size = (uint32_t)warps * d->subgroup;
        d->threads = d->local_size;
        d->tile_h = warps * wr;
        d->shared_bytes = conv_shared(k, d->tile_h, 0);
        break;
    }
    case Family::SG16:
        d->module = "c3_sg16" + ops + "_t" + std::to_string(kSgRows[v]) + "r1";
        d->subgroup = 16;
        d->tile_h = kSgRows[v];
        d->threads = (uint32_t)(16 * (k.coutp / 16) * d->tile_h);  // a subgroup per row and 16-channel group
        d->shared_bytes = conv_shared(k, d->tile_h, 0);
        break;
    case Family::PLAIN:
        d->module = "c3_plain" + ops + "_t" + std::to_string(kSgRows[v]) + "r1";
        d->subgroup = 0;  // any
        d->tile_h = kSgRows[v];
        d->threads = (uint32_t)(8 * (k.coutp / 16) * d->tile_h);  // 8 threads (2 channels each) per row and 16-channel group
        d->shared_bytes = conv_shared(k, d->tile_h, 0);
        break;
    default:
        return fail(why, "no kernel family");
    }
    return finish(dev, d, why);
}

bool conv_head_fp8_dispatch(const Device &dev, const ConvKey &k, int v, Dispatch *d, std::string *why)
{
    if (!dev.info().cm16_fp8 || v < 0 || v >= kConvVariants) return fail(why, "fp8 head unavailable");
    if ((k.in != 1 && k.in != 2) || k.out != 0 || k.gate != 0 || k.act < 0 || k.act > 2 || k.cinp != 16 ||
        (k.coutp != 32 && k.coutp != 48 && k.coutp != 64))
        return fail(why, "unsupported fp8 head shape");
    *d = Dispatch{};
    const int warps = kCmCbTile[v][0], wr = kCmCbTile[v][1];
    d->module = "c3_cm16_i16_o" + std::to_string(k.coutp) + "_n" + std::to_string(k.in) + "a" + std::to_string(k.act) +
                "g0o0_fp8o_w" + std::to_string(warps) + "r" + std::to_string(wr);
    d->subgroup = 32;
    d->local_size = (uint32_t)warps * 32u;
    d->threads = d->local_size;
    d->tile_w = 16;
    d->tile_h = warps * wr;
    d->shared_bytes = conv_shared(k, d->tile_h, 0);
    return finish(dev, d, why);
}

bool conv_fp8_dispatch(const Device &dev, int c, int act, bool fp8_in, bool fp8_out, int v, Dispatch *d, std::string *why)
{
    if (!dev.info().cm16_fp8 || v < 0 || v >= kConvVariants) return fail(why, "fp8 body unavailable");
    if ((c != 32 && c != 48 && c != 64) || act < 0 || act > 3 || (!fp8_in && !fp8_out))
        return fail(why, "unsupported fp8 body shape");
    *d = Dispatch{};
    int rw = 0, nw = 0, wr = 0, tw = 0;
    const char *tag = "";
    if (c == 64) {
        if (fp8_in && fp8_out) {
            static const int cfg[2][4] = {{2, 2, 4, 32}, {4, 2, 1, 32}};
            static const char *tags[2] = {"r2n2w4t32", "r4n2w1t32"};
            rw = cfg[v][0]; nw = cfg[v][1]; wr = cfg[v][2]; tw = cfg[v][3]; tag = tags[v];
        } else {
            static const int cfg[2][4] = {{2, 2, 2, 32}, {4, 2, 1, 32}};
            static const char *tags[2] = {"r2n2w2t32", "r4n2w1t32"};
            rw = cfg[v][0]; nw = cfg[v][1]; wr = cfg[v][2]; tw = cfg[v][3]; tag = tags[v];
        }
    } else if (c == 48) {
        if (fp8_in && fp8_out) {
            static const int cfg[2][4] = {{4, 1, 2, 32}, {8, 1, 1, 32}};
            static const char *tags[2] = {"r4n1w2t32", "r8n1w1t32"};
            rw = cfg[v][0]; nw = cfg[v][1]; wr = cfg[v][2]; tw = cfg[v][3]; tag = tags[v];
        } else {
            static const int cfg[2][4] = {{2, 1, 2, 32}, {4, 1, 1, 32}};
            static const char *tags[2] = {"r2n1w2t32", "r4n1w1t32"};
            rw = cfg[v][0]; nw = cfg[v][1]; wr = cfg[v][2]; tw = cfg[v][3]; tag = tags[v];
        }
    } else {
        static const int cfg[2][4] = {{4, 1, 2, 32}, {4, 1, 2, 16}};
        static const char *tags[2] = {"r4n1w2t32", "r4n1w2t16"};
        rw = cfg[v][0]; nw = cfg[v][1]; wr = cfg[v][2]; tw = cfg[v][3]; tag = tags[v];
    }
    d->module = "c3_fp8_c" + std::to_string(c) + "_a" + std::to_string(act) + "_i" + std::to_string(fp8_in ? 1 : 0) + "o" +
                std::to_string(fp8_out ? 1 : 0) + "_" + tag;
    d->subgroup = 32;
    d->local_size = (uint32_t)(rw * nw * 32);
    d->threads = d->local_size;
    d->tile_w = tw;
    d->tile_h = rw * wr;
    const uint32_t halo_b = (uint32_t)((d->tile_h + 2) * (tw + 2) * (c + 16));
    const uint32_t stage_b = (uint32_t)(d->tile_h * tw * (fp8_out ? (c + 16) : (c + 8) * 2));
    d->shared_bytes = fp8_in ? (halo_b > stage_b ? halo_b : stage_b) : (halo_b + stage_b);
    return finish(dev, d, why);
}

bool fused2_fp8_dispatch(const Device &dev, int act, bool fp8_out, int w, Dispatch *d, std::string *why)
{
    if (!dev.info().cm16_fp8) return fail(why, "fp8 fused2 unavailable");
    if (act != 1 && act != 2) return fail(why, "unsupported fused2 activation");
    *d = Dispatch{};
    const int tw = w >= 60 ? 30 : 14;
    d->module = "c3_fp8_f2_c32_a" + std::to_string(act) + "_o" + std::to_string(fp8_out ? 1 : 0) + "_tw" + std::to_string(tw);
    d->subgroup = 32;
    d->local_size = 256;
    d->threads = 256;
    d->tile_w = tw;
    d->tile_h = 14;
    d->shared_bytes = (uint32_t)((tw + 4) * 18 * 48);
    return finish(dev, d, why);
}

bool concat_dispatch(const Device &dev, int c, int nsrc, Dispatch *d, std::string *why)
{
    *d = Dispatch{};
    const std::string base = "_c" + std::to_string(c) + "_s" + std::to_string(nsrc);
    d->tile_px = 64;
    d->shared_bytes = (uint32_t)(nsrc * 64 * (c + 8) * 2);
    switch (dev.family()) {
    case Family::CM16:
        if (dev.info().cm16_col_b) {
            // COLB stages one source at a time per subgroup (M * (c + 8) * 2 bytes), so 8 warps
            // (M = 128) fits well inside 32 KiB for every channel width and source count.
            const uint32_t w8_bytes = (uint32_t)(128 * (c + 8) * 2);
            const int w = w8_bytes <= dev.info().max_shared ? 8 : 4;
            d->module = "cat_cm16" + base + "_cb_w" + std::to_string(w);
            d->subgroup = 32;
            d->local_size = (uint32_t)w * d->subgroup;
            d->threads = d->local_size;
            d->tile_px = 16 * w;
            d->shared_bytes = (uint32_t)(d->tile_px * (c + 8) * 2);
        } else {
            d->module = "cat_cm16" + base + "_w4";
            d->subgroup = 32;
            d->local_size = 4 * d->subgroup;
            d->threads = d->local_size;
        }
        break;
    case Family::SG16:
    case Family::PLAIN: {
        // 4 blocks of 16 pixels, or 2 where that tile passes the shared memory (64 channels x 4
        // sources: 36 KB, over the 32 KB of Intel Xe and phones)
        const int pb = d->shared_bytes <= dev.info().max_shared ? 4 : 2;
        const bool sg = dev.family() == Family::SG16;
        d->module = std::string(sg ? "cat_sg16" : "cat_plain") + base + "_b" + std::to_string(pb);
        d->subgroup = sg ? 16 : 0;
        d->threads = (uint32_t)((sg ? 16 : 8) * (c / 16) * pb);
        d->tile_px = 16 * pb;
        d->shared_bytes = (uint32_t)(nsrc * d->tile_px * (c + 8) * 2);
        break;
    }
    default:
        return fail(why, "no kernel family");
    }
    return finish(dev, d, why);
}

std::vector<uint16_t> pack_weights(Family f, const uint16_t *w, int taps, int cin, int cin_pad, int cout, int cout_pad,
                                   bool col_b)
{
    std::vector<uint16_t> out((size_t)taps * cin_pad * cout_pad, 0);
    if (f == Family::SG16 || f == Family::PLAIN) {
        const int KC = cin_pad / 16, NG = cout_pad / 16;
        for (int t = 0; t < taps; t++)
            for (int kc = 0; kc < KC; kc++)
                for (int g = 0; g < NG; g++)
                    for (int l = 0; l < 16; l++)
                        for (int k = 0; k < 16; k++) {
                            const int ci = kc * 16 + k, co = g * 16 + l;
                            if (ci < cin && co < cout)
                                out[((((size_t)t * KC + kc) * NG + g) * 16 + l) * 16 + k] = w[((size_t)t * cin + ci) * cout + co];
                        }
    } else if (col_b) {
        for (int t = 0; t < taps; t++)
            for (int ci = 0; ci < cin; ci++)
                for (int co = 0; co < cout; co++)
                    out[((size_t)t * cout_pad + co) * cin_pad + ci] = w[((size_t)t * cin + ci) * cout + co];
    } else {
        for (int t = 0; t < taps; t++)
            for (int ci = 0; ci < cin; ci++)
                for (int co = 0; co < cout; co++)
                    out[((size_t)t * cin_pad + ci) * cout_pad + co] = w[((size_t)t * cin + ci) * cout + co];
    }
    return out;
}

std::vector<uint16_t> pack_vector(const float *v, int n, int npad)
{
    std::vector<uint16_t> out(npad, 0);
    for (int i = 0; i < n; i++) out[i] = ajinative::float_to_half_bits(v[i]);
    return out;
}

std::vector<float> pack_vector_f32(const float *v, int n, int npad)
{
    std::vector<float> out(npad, 0.0f);
    for (int i = 0; i < n; i++) out[i] = v[i];
    return out;
}

namespace {
uint8_t float_to_fp8_e4m3(float x)
{
    if (!(x == x)) return 0;
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    const uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    const float a = std::fabs(x);
    if (a >= 448.0f) return sign | 0x7Eu;
    if (a < 0.0009765625f) return sign;
    uint32_t ab;
    std::memcpy(&ab, &a, 4);
    const int exp = (int)((ab >> 23) & 0xFFu) - 127;
    const uint32_t mant = ab & 0x7FFFFFu;
    if (exp < -6) {
        const uint32_t shift = (uint32_t)(-6 - exp);
        const uint32_t full = (1u << 23) | mant;
        const uint32_t rshift = 20u + shift;
        const uint32_t half = 1u << (rshift - 1u);
        const uint32_t q = (full + half - 1u + ((full >> rshift) & 1u)) >> rshift;
        if (q >= 8u) return sign | 0x08u;
        return sign | (uint8_t)q;
    }
    const uint32_t half = 1u << 19;
    uint32_t m3 = (mant + half - 1u + ((mant >> 20) & 1u)) >> 20;
    int e4 = exp + 7;
    if (m3 == 8u) {
        m3 = 0;
        e4++;
    }
    if (e4 > 15 || (e4 == 15 && m3 > 6)) return sign | 0x7Eu;
    return sign | (uint8_t)((e4 << 3) | m3);
}
}  // namespace

void pack_weights_fp8(const uint16_t *w, const float *bias, int taps, int cin, int cin_pad, int cout, int cout_pad,
                      float in_scale, float out_scale, std::vector<uint8_t> *w_out, std::vector<float> *params_out)
{
    w_out->assign((size_t)taps * cout_pad * cin_pad, 0);
    params_out->assign((size_t)2 * cout_pad, 0.0f);
    for (int co = 0; co < cout; co++) {
        float wmax = 1e-6f;
        for (int t = 0; t < taps; t++)
            for (int ci = 0; ci < cin; ci++) {
                const float v = std::fabs(ajinative::half_bits_to_float(w[((size_t)t * cin + ci) * cout + co]));
                if (v > wmax) wmax = v;
            }
        const float ws = 448.0f / wmax;
        for (int t = 0; t < taps; t++)
            for (int ci = 0; ci < cin; ci++) {
                const float v = ajinative::half_bits_to_float(w[((size_t)t * cin + ci) * cout + co]);
                (*w_out)[((size_t)t * cout_pad + co) * cin_pad + ci] = float_to_fp8_e4m3(v * ws);
            }
        (*params_out)[co] = out_scale / (ws * in_scale);
        (*params_out)[cout_pad + co] = bias[co] * out_scale;
    }
}

}  // namespace ajivk
