// vk/executor.cpp — see executor.h.
#include "vk/executor.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

#include "native/layout.h"
#include "native/pack.h"

namespace ajivk {

using ajinative::kModelInput;
using ajinative::kModelOutput;
using ajinative::Plan;
using ajinative::PlanStep;
using ajinative::PlanWeights;

namespace {

void compute_barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags src_access, VkPipelineStageFlags dst,
                     VkAccessFlags dst_access)
{
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void step_barrier(VkCommandBuffer cb)
{
    compute_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

}  // namespace

Executor::~Executor()
{
    VkDevice d = dev_.device();
    vkDeviceWaitIdle(d);
    if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
    for (Buffer &b : owned_) dev_.destroy(b);
    if (!io_external_) {
        dev_.destroy(in_);
        dev_.destroy(out_);
    }
}

void Executor::bind_io(VkBuffer in, VkBuffer out)
{
    std::vector<VkDescriptorBufferInfo> bi(io_refs_.size());
    std::vector<VkWriteDescriptorSet> wr(io_refs_.size());
    for (size_t i = 0; i < io_refs_.size(); i++) {
        bi[i] = {io_refs_[i].output ? out : in, 0, VK_WHOLE_SIZE};
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = io_refs_[i].set;
        wr[i].dstBinding = io_refs_[i].binding;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(dev_.device(), (uint32_t)wr.size(), wr.data(), 0, nullptr);
    if (!io_external_) {
        vkDeviceWaitIdle(dev_.device());
        bytes_ -= in_.size + out_.size;
        dev_.destroy(in_);
        dev_.destroy(out_);
    }
    io_external_ = true;
    in_ = Buffer{};
    out_ = Buffer{};
    in_.buf = in;
    out_.buf = out;
}

std::unique_ptr<Executor> Executor::create(Device &dev, const Plan &plan, int in_w, int in_h, std::string *why)
{
    auto fail = [&](const std::string &m) -> std::unique_ptr<Executor> {
        if (why) *why = m;
        return nullptr;
    };
    std::string reason;
    const bool trace = std::getenv("AJI_VK_TRACE") != nullptr;
    auto t_mark = std::chrono::steady_clock::now();
    auto mark = [&](const char *what) {
        const auto now = std::chrono::steady_clock::now();
        if (trace) std::fprintf(stderr, "aji_vk: create: %s %.1f ms\n", what, std::chrono::duration<double, std::milli>(now - t_mark).count());
        t_mark = now;
    };
    ajinative::Layout L;
    if (!ajinative::layout(plan, in_w, in_h, &L, &reason)) return fail(reason);
    const Family fam = dev.family();

    std::unique_ptr<Executor> e(new Executor(dev));
    e->u_ = L.u;
    e->grid_ = plan.grid;
    e->W_ = L.W;
    e->H_ = L.H;
    e->out_w_ = L.out_w;
    e->out_h_ = L.out_h;
    if (!dev.make_buffer(&e->in_, (VkDeviceSize)3 * in_w * in_h * 2, false, &reason) ||
        !dev.make_buffer(&e->out_, (VkDeviceSize)3 * L.out_w * L.out_h * 2, false, &reason))
        return fail(reason);
    e->bytes_ += e->in_.size + e->out_.size;

    mark("input/output buffers");
    // RDNA4 FP8 (E4M3) hardware WMMA + 2-layer LDS fusion (moved ahead of feature buffer
    // allocation so horizontal strip tiling knows exact per-row FP8/FP16 working set sizes):
    //   1) Compact-style chains (C=32 or C=64, ACT=1|2, unshuffle=1, no gates):
    //      FP16 head (FP8_OUT=1) -> fused2_fp8 pairs (C=32) or TW=32 conv_fp8 (C=64) -> FP16 tail.
    //   2) SPANF3 gated blocks (C=48 or C=64, ACT=1, GATE=2):
    //      conv1 (FP8_IN=0 reading FP16 x -> FP8 t1) + conv2 (FP8 t1 -> FP8 t2, or FP16 t2 on the
    //      last block where concat1x1 also reads t2) + conv3_fp8_gate2 (TW=32 FP8 t2 + FP16 x -> FP16 y).
    constexpr float kFp8CompactScale = 4.0f;
    float span_fp8_scale = 4.0f;
    if (const char *sc_env = std::getenv("AJI_VK_FP8_SCALE")) {
        const float sv = std::strtof(sc_env, nullptr);
        if (sv >= 0.25f && sv <= 64.0f) span_fp8_scale = sv;
    }
    const int nfeat = (int)plan.channels.size();
    std::vector<bool> tensor_fp8(nfeat, false);
    std::vector<bool> fuse_pair(plan.steps.size(), false);
    std::vector<bool> span_conv1_fp8(plan.steps.size(), false);
    std::vector<bool> span_conv2_fp8(plan.steps.size(), false);
    std::vector<bool> span_gate2_fp8(plan.steps.size(), false);
    std::vector<int> src_readers(nfeat, 0), other_readers(nfeat, 0), tbuf = L.buffer;
    bool any_fused = false;
    if (dev.info().cm16_fp8) {
        int plain_body = 0;
        bool has_gate = false;
        std::vector<bool> prod_ok(nfeat, false), non_fp8_read(nfeat, false);
        for (size_t i = 0; i < plan.steps.size(); i++) {
            const PlanStep &p = plan.steps[i];
            if (p.kind == PlanStep::CONCAT) {
                for (int k = 0; k < p.nsrc && k < 4; k++) {
                    if (p.srcs[k] >= 0) { non_fp8_read[p.srcs[k]] = true; other_readers[p.srcs[k]]++; }
                }
                continue;
            }
            if (p.gate != 0) has_gate = true;
            const int ci = L.cin_pad[i], co = L.cout_pad[i];
            const bool act_ok = p.act == 1 || p.act == 2, w_ok = co == 32 || co == 64;
            const bool is_head = (p.in == 1 || p.in == 2) && p.out == 0 && p.gate == 0 && act_ok && ci == 16 && w_ok;
            const bool is_body = p.in == 0 && p.out == 0 && p.gate == 0 && act_ok && ci == co && w_ok;
            const bool is_tail_fp8 = p.in == 0 && p.out == 1 && p.gate == 0 && p.act == 0 && (ci == 32 || ci == 64) && co == 16;
            if (is_body) plain_body++;
            if (p.dst >= 0 && (is_head || is_body)) prod_ok[p.dst] = true;
            if (p.resid >= 0) { non_fp8_read[p.resid] = true; other_readers[p.resid]++; }
            if (p.src >= 0) {
                if (is_body || is_tail_fp8) src_readers[p.src]++;
                else { non_fp8_read[p.src] = true; other_readers[p.src]++; }
            }
        }
        if (!has_gate && plain_body >= 4 && plan.unshuffle == 1) {
            for (int t = 0; t < nfeat; t++) tensor_fp8[t] = prod_ok[t] && !non_fp8_read[t] && src_readers[t] > 0;
            for (size_t i = 0; e->W_ >= 60 && i + 1 < plan.steps.size(); i++) {
                const PlanStep &p = plan.steps[i], &p2 = plan.steps[i + 1];
                if (p.kind == PlanStep::CONV && p2.kind == PlanStep::CONV && p.in == 0 && p.out == 0 && p.gate == 0 &&
                    (p.act == 1 || p.act == 2) && p2.in == 0 && p2.out == 0 && p2.gate == 0 && p2.act == p.act &&
                    L.cin_pad[i] == 32 && L.cout_pad[i] == 32 && L.cin_pad[i + 1] == 32 && L.cout_pad[i + 1] == 32 &&
                    p.src >= 0 && tensor_fp8[p.src] && p.dst >= 0 && p2.src == p.dst &&
                    src_readers[p.dst] == 1 && other_readers[p.dst] == 0 && tensor_fp8[p.dst]) {
                    fuse_pair[i++] = any_fused = true;
                }
            }
        } else if (has_gate) {
            std::vector<int> all_src_readers(nfeat, 0), non_src_readers(nfeat, 0);
            for (size_t i = 0; i < plan.steps.size(); i++) {
                const PlanStep &p = plan.steps[i];
                if (p.kind == PlanStep::CONCAT) {
                    for (int k = 0; k < p.nsrc && k < 4; k++) if (p.srcs[k] >= 0) non_src_readers[p.srcs[k]]++;
                } else {
                    if (p.src >= 0) all_src_readers[p.src]++;
                    if (p.resid >= 0) non_src_readers[p.resid]++;
                }
            }
            for (size_t i = 0; i + 2 < plan.steps.size(); i++) {
                const PlanStep &p1 = plan.steps[i], &p2 = plan.steps[i + 1], &p3 = plan.steps[i + 2];
                const int c = L.cin_pad[i];
                if (p1.kind == PlanStep::CONV && p2.kind == PlanStep::CONV && p3.kind == PlanStep::CONV &&
                    (c == 48 || c == 64) && L.cout_pad[i] == c && L.cin_pad[i + 1] == c && L.cout_pad[i + 1] == c &&
                    L.cin_pad[i + 2] == c && L.cout_pad[i + 2] == c &&
                    p1.in == 0 && p1.out == 0 && p1.act == 1 && p1.gate == 0 && p1.resid == -1 &&
                    p2.in == 0 && p2.out == 0 && p2.act == 1 && p2.gate == 0 && p2.resid == -1 &&
                    p3.in == 0 && p3.out == 0 && p3.act == 0 && p3.gate == 2 && p3.resid >= 0 &&
                    p1.src >= 0 && p1.dst >= 0 && p2.src == p1.dst && p2.dst >= 0 && p3.src == p2.dst) {
                    if (all_src_readers[p1.dst] == 1 && non_src_readers[p1.dst] == 0) {
                        span_conv1_fp8[i] = true;
                        span_conv2_fp8[i + 1] = true;
                        tensor_fp8[p1.dst] = true;
                        if (all_src_readers[p2.dst] == 1 && non_src_readers[p2.dst] == 0) {
                            span_gate2_fp8[i + 2] = true;
                            tensor_fp8[p2.dst] = true;
                        }
                    } else if (all_src_readers[p2.dst] == 1 && non_src_readers[p2.dst] == 0) {
                        // Last SPAN block: concat1x1 reads p1.dst as FP16, so p1 stays FP16 while
                        // p2 reads FP16 p1.dst -> FP8 p2.dst and p3 runs FP8 gate2!
                        span_conv1_fp8[i + 1] = true;
                        span_gate2_fp8[i + 2] = true;
                        tensor_fp8[p2.dst] = true;
                    }
                    i += 2;
                }
            }
        }
    }

    // AMD Infinity Cache horizontal strip tiling (100% bit-exact):
    // Compute the exact vertical receptive-field radius R_after of all 3x3 convs after the head
    // (the head reads real image halo rows directly from NCHW input, so its output has 0 border
    // corruption). On memory-bandwidth-bound networks (C <= 48, or 64-ch gated SPAN in FP8) whose
    // full-frame feature buffers overflow the 64 MiB Infinity Cache, split H into balanced strips
    // with R_after-row overlap so ping-pong tensors stay L3-resident and VRAM drops proportionally.
    // Compute-bound 64-ch networks stay whole-frame unless AJI_VK_STRIP_H=<N> is explicitly set.
    e->buf_H_ = e->H_;
    {
        bool strip_ok = !plan.steps.empty() && e->H_ > 64;
        bool has_gate = false, any_fp8 = false;
        int max_ch = 0;
        for (int t = 0; t < nfeat; t++) {
            if (plan.channels[t] > max_ch) max_ch = plan.channels[t];
            if (tensor_fp8[t]) any_fp8 = true;
        }
        std::vector<int> rad(nfeat, 0);
        int r_after = 0;
        size_t pair_row_bytes = 0;  // dominant 2-tensor working set per row (src + dst of body conv)
        for (size_t i = 0; i < plan.steps.size(); i++) {
            const PlanStep &p = plan.steps[i];
            if (p.kind == PlanStep::CONCAT) {
                has_gate = true;
                int r = 0;
                for (int k = 0; k < p.nsrc && k < 4; k++) {
                    if (p.srcs[k] == kModelInput || p.srcs[k] == kModelOutput) strip_ok = false;
                    if (p.srcs[k] >= 0 && rad[p.srcs[k]] > r) r = rad[p.srcs[k]];
                }
                if (p.dst == kModelOutput) strip_ok = false;
                if (p.dst >= 0) rad[p.dst] = r;
            } else {
                if (p.gate != 0) has_gate = true;
                if (p.src == kModelInput && p.in == 0) strip_ok = false;
                if (p.dst == kModelOutput && p.out == 0) strip_ok = false;
                if (p.resid == kModelInput && p.out == 0) strip_ok = false;
                int r = 0;
                if (p.in == 0) {
                    if (p.src >= 0) r = rad[p.src] + 1;
                    if (p.resid >= 0 && rad[p.resid] > r) r = rad[p.resid];
                }
                if (p.in == 0 && p.out == 0 && p.src >= 0 && p.dst >= 0) {
                    size_t rb = (size_t)e->W_ * plan.channels[p.src] * (tensor_fp8[p.src] ? 1u : 2u) +
                                (size_t)e->W_ * plan.channels[p.dst] * (tensor_fp8[p.dst] ? 1u : 2u);
                    if (rb > pair_row_bytes) pair_row_bytes = rb;
                }
                if (p.dst >= 0) rad[p.dst] = r;
                else if (p.dst == kModelOutput && r > r_after) r_after = r;
            }
        }
        const char *strip_env = std::getenv("AJI_VK_STRIP_H");
        int want_strip = 0;
        if (strip_ok) {
            if (strip_env) {
                want_strip = std::atoi(strip_env);
            } else if (dev.info().vendor == 0x1002 && pair_row_bytes > 0) {
                // Enable automatically only where 3-run alternating medians beat whole-frame on
                // RDNA4: 32-ch Compact chains (FP16 & FP8, heavily BW-bound at 1080p) and 48-ch
                // FP8 SPANF3 (keeps FP16 resid + FP8 body maps inside 64 MiB Infinity Cache).
                const bool auto_strip = (max_ch <= 32 && !has_gate) || (max_ch <= 48 && has_gate && any_fp8);
                constexpr size_t kCacheOverflow = 64u * 1024u * 1024u;
                const size_t budget = (has_gate && any_fp8 && max_ch <= 48) ? (42u * 1024u * 1024u)
                                                                            : (60u * 1024u * 1024u);
                if (auto_strip && pair_row_bytes * (size_t)e->H_ > kCacheOverflow) {
                    const int max_h = (int)(budget / pair_row_bytes);
                    const int cand = max_h - 2 * r_after;
                    if (cand >= 64 && cand >= 4 * r_after) want_strip = cand;
                }
            }
        }
        if (strip_ok && want_strip > 0 && want_strip + 2 * r_after < e->H_) {
            const int nstrips = (e->H_ + want_strip - 1) / want_strip;
            if (nstrips >= 2) {
                const int bal_h = (e->H_ + nstrips - 1) / nstrips;
                const int max_sh = bal_h + 2 * r_after < e->H_ ? bal_h + 2 * r_after : e->H_;
                if (max_sh < e->H_) {
                    e->strip_h_ = bal_h;
                    e->strip_halo_ = r_after;
                    e->buf_H_ = max_sh;
                }
            }
        }
    }

    // feature buffers, sized to buf_H_ (strip height when strip tiling is active, else H_)
    std::vector<int> fbuf;
    // Slack after each feature map: the cm16 kernels load a gate's block input 16 pixels at a
    // time, and the last tile's columns past W run off the end.
    // The overrun is up to 15 pixels of the widest feature map.
    int widest = 16;
    for (int c : plan.channels) widest = c > widest ? c : widest;
    for (int c : L.cout_pad) widest = c > widest ? c : widest;
    const size_t kSlack = (size_t)16 * widest * 2;
    auto scale_buf_bytes = [&](size_t full_need) -> size_t {
        return (full_need / (size_t)e->H_) * (size_t)e->buf_H_;
    };
    for (size_t need : L.buffer_bytes) {
        Buffer b;
        if (!dev.make_buffer(&b, scale_buf_bytes(need) + kSlack, false, &reason)) return fail("feature buffer: " + reason);
        fbuf.push_back((int)e->owned_.size());
        e->owned_.push_back(b);
        e->bytes_ += b.size;
    }
    if (any_fused) {
        // Re-color buffers on the post-fusion step graph so fused steps never alias src == dst.
        struct FStep { int r[4] = {-1, -1, -1, -1}; int nr = 0; int dst = -1; };
        std::vector<FStep> fs;
        for (size_t i = 0; i < plan.steps.size(); i++) {
            const PlanStep &p = plan.steps[i];
            FStep s;
            if (fuse_pair[i]) {
                s.r[0] = p.src; s.nr = 1; s.dst = plan.steps[i + 1].dst;
                i++;
            } else if (p.kind == PlanStep::CONCAT) {
                for (int k = 0; k < p.nsrc && k < 4; k++) s.r[s.nr++] = p.srcs[k];
                s.dst = p.dst;
            } else {
                s.r[s.nr++] = p.src;
                if (p.resid >= 0) s.r[s.nr++] = p.resid;
                s.dst = p.dst;
            }
            fs.push_back(s);
        }
        std::vector<int> last(nfeat, -1);
        for (int si = 0; si < (int)fs.size(); si++)
            for (int k = 0; k < fs[si].nr; k++)
                if (fs[si].r[k] >= 0) last[fs[si].r[k]] = si;
        std::vector<int> col(nfeat, -1), free_at;
        for (int si = 0; si < (int)fs.size(); si++) {
            const int d = fs[si].dst;
            if (d < 0) continue;
            int pick = -1;
            for (int b = 0; b < (int)free_at.size(); b++) {
                if (free_at[b] >= si) continue;
                bool clash = false;
                for (int k = 0; k < fs[si].nr; k++)
                    if (fs[si].r[k] >= 0 && col[fs[si].r[k]] == b) clash = true;
                if (!clash) { pick = b; break; }
            }
            if (pick < 0) { pick = (int)free_at.size(); free_at.push_back(-1); }
            col[d] = pick;
            free_at[pick] = last[d] > si ? last[d] : si;
        }
        size_t max_buf_bytes = 0;
        for (size_t need : L.buffer_bytes) if (need > max_buf_bytes) max_buf_bytes = need;
        while (fbuf.size() < free_at.size()) {
            Buffer b;
            if (!dev.make_buffer(&b, scale_buf_bytes(max_buf_bytes) + kSlack, false, &reason))
                return fail("feature buffer: " + reason);
            fbuf.push_back((int)e->owned_.size());
            e->owned_.push_back(b);
            e->bytes_ += b.size;
        }
        tbuf = col;
    }
    auto upload_raw = [&](const void *data, size_t bytes, VkBuffer *out) -> bool {
        Buffer b;
        if (!dev.make_buffer(&b, bytes, false, &reason) || !dev.upload(b, data, bytes, &reason)) {
            dev.destroy(b);
            return false;
        }
        e->owned_.push_back(b);
        e->bytes_ += b.size;
        e->weight_bytes_ += b.size;
        *out = b.buf;
        return true;
    };
    auto upload = [&](const std::vector<uint16_t> &h, VkBuffer *out) -> bool {
        return upload_raw(h.data(), h.size() * 2, out);
    };
    // norm: a step reading the normalized model input, whose mean and scale follow the bias
    auto upload_conv = [&](const PlanWeights &pw, int cin_pad, int cout_pad, VkBuffer *w, VkBuffer *bias, VkBuffer *slope,
                           const PlanStep *norm = nullptr) -> bool {
        if (!upload(pack_weights(fam, pw.w.data(), pw.taps, pw.cin, cin_pad, pw.cout, cout_pad, dev.info().cm16_col_b), w))
            return false;
        std::vector<uint16_t> bv = pack_vector(pw.bias.data(), pw.cout, cout_pad);
        if (norm) {
            bv.resize((size_t)cout_pad + 8, 0);
            for (int c = 0; c < 3; c++) {
                bv[(size_t)cout_pad + c] = ajinative::float_to_half_bits(norm->in_mean[c]);
                bv[(size_t)cout_pad + 3 + c] = ajinative::float_to_half_bits(norm->in_scale[c]);
            }
        }
        if (!upload(bv, bias)) return false;
        if (slope && !pw.slope.empty() && !upload(pack_vector(pw.slope.data(), pw.cout, cout_pad), slope)) return false;
        return true;
    };
    auto tensor_mapped = [&](int t) -> VkBuffer {
        if (t == kModelInput) return e->in_.buf;
        if (t == kModelOutput) return e->out_.buf;
        if (t >= 0 && t < (int)tbuf.size() && tbuf[t] >= 0) return e->owned_[fbuf[tbuf[t]]].buf;
        return dev.dummy();
    };

    mark("feature buffers");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)(plan.steps.size() * Device::kBindings)};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = (uint32_t)plan.steps.size();
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkResult r = vkCreateDescriptorPool(dev.device(), &dpi, nullptr, &e->pool_);
    if (r != VK_SUCCESS) return fail(std::string("vkCreateDescriptorPool failed: ") + result_name(r));

    for (size_t i = 0; i < plan.steps.size(); i++) {
        const PlanStep &p = plan.steps[i];
        Step st;
        VkBuffer b[Device::kBindings];
        for (VkBuffer &x : b) x = dev.dummy();
        if (p.kind == PlanStep::CONCAT) {
            st.concat = true;
            if (!concat_dispatch(dev, p.c, p.nsrc, &st.disp[0], &reason)) return fail("concat: " + reason);
            for (int k = 0; k < p.nsrc && k < 4; k++) b[k] = tensor_mapped(p.srcs[k]);
            b[4] = tensor_mapped(p.dst);
            if (!upload_conv(p.w, L.cin_pad[i], L.cout_pad[i], &b[5], &b[6], nullptr)) return fail("weights: " + reason);
        } else {
            ConvKey k;
            k.cinp = L.cin_pad[i];
            k.coutp = L.cout_pad[i];
            k.in = p.in;
            k.act = p.act;
            k.gate = p.gate;
            k.out = p.out;
            const bool src_fp8 = p.src >= 0 && tensor_fp8[p.src];
            const bool dst_fp8 = p.dst >= 0 && tensor_fp8[p.dst];
            const bool is_head_fp8 = dev.info().cm16_fp8 && !src_fp8 && dst_fp8 && (p.in == 1 || p.in == 2) &&
                                     p.out == 0 && p.gate == 0 && (p.act == 1 || p.act == 2) && k.cinp == 16 &&
                                     (k.coutp == 32 || k.coutp == 64);
            const bool is_body_fp8 = span_conv1_fp8[i] || span_conv2_fp8[i] ||
                                     (dev.info().cm16_fp8 && src_fp8 && p.in == 0 && p.out == 0 && p.gate == 0 &&
                                      (p.act == 1 || p.act == 2) && k.cinp == k.coutp && (k.cinp == 32 || k.cinp == 64));
            const bool is_tail_fp8 = dev.info().cm16_fp8 && src_fp8 && p.in == 0 && p.out == 1 && p.gate == 0 &&
                                     p.act == 0 && (k.cinp == 32 || k.cinp == 64) && k.coutp == 16;
            if (fuse_pair[i]) {
                const PlanStep &p2 = plan.steps[i + 1];
                const int ch = k.cinp;
                const bool dst2_fp8 = p2.dst >= 0 && tensor_fp8[p2.dst];
                std::string fw;
                if (!fused2_fp8_dispatch(dev, ch, true, p.act, dst2_fp8, e->W_, &st.disp[0], &fw))
                    return fail("fp8 fused2: " + fw);
                st.nvar = 1;
                b[0] = tensor_mapped(p.src);
                b[2] = tensor_mapped(p2.dst);
                std::vector<uint8_t> w1, w2;
                std::vector<float> prm1, prm2, prm((size_t)6 * ch, 0.0f);
                pack_weights_fp8(p.w.w.data(), p.w.bias.data(), p.w.taps, p.w.cin, ch, p.w.cout, ch,
                                 kFp8CompactScale, kFp8CompactScale, &w1, &prm1);
                pack_weights_fp8(p2.w.w.data(), p2.w.bias.data(), p2.w.taps, p2.w.cin, ch, p2.w.cout, ch,
                                 kFp8CompactScale, dst2_fp8 ? kFp8CompactScale : 1.0f, &w2, &prm2);
                w1.insert(w1.end(), w2.begin(), w2.end());
                for (int c = 0; c < ch; c++) {
                    prm[(size_t)0 * ch + c] = prm1[c];
                    prm[(size_t)1 * ch + c] = prm1[(size_t)ch + c];
                    prm[(size_t)3 * ch + c] = prm2[c];
                    prm[(size_t)4 * ch + c] = prm2[(size_t)ch + c];
                    if (p.act == 2 && c < (int)p.w.slope.size()) prm[(size_t)2 * ch + c] = p.w.slope[c];
                    if (p2.act == 2 && c < (int)p2.w.slope.size()) prm[(size_t)5 * ch + c] = p2.w.slope[c];
                }
                if (!upload_raw(w1.data(), w1.size(), &b[3]) || !upload_raw(prm.data(), prm.size() * 4, &b[4]))
                    return fail("fp8 fused2 weights: " + reason);
                i++;
            } else if (span_gate2_fp8[i]) {
                st.nvar = 0;
                std::string first;
                for (int v = 0; v < kConvVariants; v++) {
                    std::string fw;
                    if (conv_fp8_gate2_dispatch(dev, k.cinp, v, &st.disp[st.nvar], &fw)) st.nvar++;
                    else if (first.empty()) first = fw;
                }
                if (st.nvar == 0) return fail("fp8 gate2: " + first);
                b[0] = tensor_mapped(p.src);
                b[1] = tensor_mapped(p.resid);
                b[2] = tensor_mapped(p.dst);
                st.has_resid = true;
                std::vector<uint8_t> w8;
                std::vector<float> prm;
                pack_weights_fp8(p.w.w.data(), p.w.bias.data(), p.w.taps, p.w.cin, k.cinp, p.w.cout, k.coutp,
                                 span_fp8_scale, 1.0f, &w8, &prm);
                if (!upload_raw(w8.data(), w8.size(), &b[3]) || !upload_raw(prm.data(), prm.size() * 4, &b[4]))
                    return fail("fp8 gate2 weights: " + reason);
                if (!upload_conv(p.att, p.att.cin, p.att.cout, &b[6], &b[7], nullptr))
                    return fail("attention weights: " + reason);
            } else if (is_body_fp8) {
                const bool in_is_fp8 = !span_conv1_fp8[i];
                const float sc = (span_conv1_fp8[i] || span_conv2_fp8[i]) ? span_fp8_scale : kFp8CompactScale;
                st.nvar = 0;
                std::string first;
                for (int v = 0; v < kConvVariants; v++) {
                    std::string fw;
                    if (conv_fp8_dispatch(dev, k.cinp, in_is_fp8, p.act, dst_fp8, v, &st.disp[st.nvar], &fw)) st.nvar++;
                    else if (first.empty()) first = fw;
                }
                if (st.nvar == 0) return fail("fp8 conv: " + first);
                st.fp8_in_scale = in_is_fp8 ? 0.0f : sc;
                b[0] = tensor_mapped(p.src);
                b[2] = tensor_mapped(p.dst);
                std::vector<uint8_t> w8;
                std::vector<float> prm;
                pack_weights_fp8(p.w.w.data(), p.w.bias.data(), p.w.taps, p.w.cin, k.cinp, p.w.cout, k.coutp,
                                 sc, dst_fp8 ? sc : 1.0f, &w8, &prm);
                if (!upload_raw(w8.data(), w8.size(), &b[3]) || !upload_raw(prm.data(), prm.size() * 4, &b[4]))
                    return fail("fp8 weights: " + reason);
                if (p.act == 2 && !p.w.slope.empty()) {
                    const std::vector<float> sl = pack_vector_f32(p.w.slope.data(), p.w.cout, k.coutp);
                    if (!upload_raw(sl.data(), sl.size() * 4, &b[5])) return fail("fp8 slope: " + reason);
                }
            } else if (is_tail_fp8) {
                st.nvar = 0;
                std::string first;
                for (int v = 0; v < kConvVariants; v++) {
                    std::string fw;
                    if (conv_fp8_tail_dispatch(dev, k.cinp, v, &st.disp[st.nvar], &fw)) st.nvar++;
                    else if (first.empty()) first = fw;
                }
                if (st.nvar == 0) return fail("fp8 tail: " + first);
                b[0] = tensor_mapped(p.src);
                b[1] = tensor_mapped(p.resid);
                b[2] = tensor_mapped(p.dst);
                st.has_resid = p.resid != -1;
                st.out_clamp = p.out_clamp;
                st.is_io = true;
                st.is_tail = true;
                std::vector<uint8_t> w8;
                std::vector<float> prm;
                pack_weights_fp8(p.w.w.data(), p.w.bias.data(), p.w.taps, p.w.cin, k.cinp, p.w.cout, k.coutp,
                                 kFp8CompactScale, 1.0f, &w8, &prm);
                if (!upload_raw(w8.data(), w8.size(), &b[3]) || !upload_raw(prm.data(), prm.size() * 4, &b[4]))
                    return fail("fp8 tail weights: " + reason);
            } else {
                st.nvar = 0;
                std::string first;
                if (is_head_fp8) {
                    if (conv_head_fp8_dispatch(dev, k, &st.disp[0], &first)) st.nvar = 1;
                } else {
                    for (int v = 0; v < kConvVariants; v++) {
                        std::string w;
                        if (conv_dispatch(dev, k, v, &st.disp[st.nvar], &w)) st.nvar++;
                        else if (first.empty()) first = w;
                    }
                }
                if (st.nvar == 0) return fail("conv " + std::to_string(p.cin) + "->" + std::to_string(p.cout) + ": " + first);
                b[0] = tensor_mapped(p.src);
                b[1] = tensor_mapped(p.resid);
                b[2] = tensor_mapped(p.dst);
                st.has_resid = p.resid != -1;
                st.in_norm = p.in_norm && p.in != (int)ajinative::Input::NHWC;
                st.out_clamp = p.out_clamp && p.out != (int)ajinative::Output::NHWC;
                st.is_io = p.in != 0 || p.out != 0;
                st.is_tail = p.out != 0;
                if (!upload_conv(p.w, k.cinp, k.coutp, &b[3], &b[4], &b[5], st.in_norm ? &p : nullptr)) return fail("weights: " + reason);
                if (p.gate == (int)ajinative::Gate::Tanh1x1 &&
                    !upload_conv(p.att, p.att.cin, p.att.cout, &b[6], &b[7], nullptr))
                    return fail("attention weights: " + reason);
            }
        }
        VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsa.descriptorPool = e->pool_;
        dsa.descriptorSetCount = 1;
        const VkDescriptorSetLayout sl = dev.set_layout();
        dsa.pSetLayouts = &sl;
        if ((r = vkAllocateDescriptorSets(dev.device(), &dsa, &st.set)) != VK_SUCCESS)
            return fail(std::string("vkAllocateDescriptorSets failed: ") + result_name(r));
        VkDescriptorBufferInfo bi[Device::kBindings];
        VkWriteDescriptorSet wr[Device::kBindings];
        for (int j = 0; j < Device::kBindings; j++) {
            if (b[j] == e->in_.buf || b[j] == e->out_.buf) e->io_refs_.push_back({st.set, (uint32_t)j, b[j] == e->out_.buf});
            bi[j] = {b[j], 0, VK_WHOLE_SIZE};
            wr[j] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[j].dstSet = st.set;
            wr[j].dstBinding = (uint32_t)j;
            wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[j].pBufferInfo = &bi[j];
        }
        vkUpdateDescriptorSets(dev.device(), Device::kBindings, wr, 0, nullptr);
        e->steps_.push_back(st);
    }

    mark("weights and descriptor sets");
    // zeroed buffers, so variant timing never runs on stale bits
    {
        VkCommandBuffer cb = dev.begin();
        vkCmdFillBuffer(cb, e->in_.buf, 0, VK_WHOLE_SIZE, 0);
        for (int fi : fbuf) vkCmdFillBuffer(cb, e->owned_[fi].buf, 0, VK_WHOLE_SIZE, 0);
        if (!dev.submit_wait(cb, &reason)) return fail(reason);
    }

    mark("zero fill");
    // Tile variants: AJI_VK_VARIANT=<n> fixes them; else the device's stored pick for the kernel
    // at this size (vk/device.h, set_cache_dir); else timed when the queue has timestamps (once
    // per kernel and size: identical steps share it) and stored. Only the pipelines a step can
    // run are compiled.
    const char *fixed = std::getenv("AJI_VK_VARIANT");
    const double tick_ns = dev.info().timestamp_ns;
    VkQueryPool qp = VK_NULL_HANDLE;
    auto compile = [&](Step &st, int v) -> bool {
        if (!st.pipe[v]) st.pipe[v] = dev.pipeline(st.disp[v].module.c_str(), st.disp[v].local_size, st.disp[v].subgroup, &reason);
        return st.pipe[v] != VK_NULL_HANDLE;
    };
    auto bail = [&](const std::string &m) -> std::unique_ptr<Executor> {
        if (qp) vkDestroyQueryPool(dev.device(), qp, nullptr);
        return fail(m);
    };
    const std::string size = "@" + std::to_string(e->W_) + "x" + std::to_string(e->buf_H_);
    std::map<std::string, std::pair<int, double>> timed;  // this create's timings
    char line[256];
    if (e->strip_h_ > 0) {
        std::snprintf(line, sizeof line, "strips: %d rows (+%d halo, buf %d / %d)\n", e->strip_h_, e->strip_halo_,
                      e->buf_H_, e->H_);
        e->desc_ += line;
    }
    for (size_t i = 0; i < e->steps_.size(); i++) {
        Step &st = e->steps_[i];
        const std::string &m0 = st.disp[0].module;
        const std::string key = m0.substr(0, m0.rfind('_')) + size;  // the kernel without its tile shape
        double ms = -1.0;
        const char *how = "";
        int v = -1;
        if (fixed) {
            v = std::atoi(fixed);
            how = " (AJI_VK_VARIANT)";
        } else if (st.nvar > 1) {
            const auto it = timed.find(key);
            if (it != timed.end()) {
                v = it->second.first;
                ms = it->second.second;
            } else if ((v = dev.cached_variant(key)) >= 0 && v < st.nvar) {
                how = " (stored)";
            } else if (tick_ns > 0) {
                if (!qp) {
                    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                    qpi.queryCount = 2;
                    if (vkCreateQueryPool(dev.device(), &qpi, nullptr, &qp) != VK_SUCCESS) qp = VK_NULL_HANDLE;
                }
                v = -1;
                for (int c = 0; qp && c < st.nvar; c++) {
                    if (!compile(st, c)) return bail(reason);
                    constexpr int kWarm = 2, kRuns = 8;
                    VkCommandBuffer cb = dev.begin();
                    vkCmdResetQueryPool(cb, qp, 0, 2);
                    const int th = e->buf_H_;
                    const int fh = e->strip_h_ > 0 ? e->H_ : 0;
                    for (int k = 0; k < kWarm; k++) e->record_step(cb, st, c, e->W_, th, 0, fh, 0, th);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                    for (int k = 0; k < kRuns; k++) e->record_step(cb, st, c, e->W_, th, 0, fh, 0, th);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                    if (!dev.submit_wait(cb, &reason)) return bail("timing the tile variants: " + reason);
                    uint64_t t[2] = {0, 0};
                    vkGetQueryPoolResults(dev.device(), qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    const double cms = (double)(t[1] - t[0]) * tick_ns * 1e-6 / kRuns;
                    if (v < 0 || cms < ms) {
                        ms = cms;
                        v = c;
                    }
                }
                if (v >= 0) {
                    timed[key] = {v, ms};
                    dev.store_variant(key, v);
                }
            }
        }
        st.variant = v >= 0 && v < st.nvar ? v : 0;
        if (!compile(st, st.variant)) return bail(reason);
        if (ms >= 0)
            std::snprintf(line, sizeof line, "%2zu %s %.3f ms\n", i, st.disp[st.variant].module.c_str(), ms);
        else
            std::snprintf(line, sizeof line, "%2zu %s%s\n", i, st.disp[st.variant].module.c_str(), how);
        e->desc_ += line;
    }
    mark("variants and pipelines");
    if (qp) vkDestroyQueryPool(dev.device(), qp, nullptr);
    return e;
}

void Executor::record_step(VkCommandBuffer cb, const Step &st, int v, int W, int H, int sy0, int full_H,
                           int crop_y0, int crop_y1) const
{
    const Dispatch &d = st.disp[v];
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipe[v]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev_.pipeline_layout(), 0, 1, &st.set, 0, nullptr);
    int32_t pc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t gx, gy;
    uint32_t pc_bytes = 16;
    if (st.concat) {
        pc[0] = W * H;
        // a 2-D grid: the guaranteed maximum per dimension is 65535 groups
        const uint32_t blocks = (uint32_t)((W * H + d.tile_px - 1) / d.tile_px);
        gx = blocks < 32768u ? blocks : 32768u;
        gy = (blocks + gx - 1) / gx;
    } else {
        pc[0] = H;
        pc[1] = W;
        if (st.fp8_in_scale > 0.0f) {
            std::memcpy(&pc[2], &st.fp8_in_scale, 4);
        } else {
            pc[2] = (st.has_resid ? 1 : 0) | (st.out_clamp ? 2 : 0);
        }
        pc[3] = st.in_norm ? 1 : 0;
        int disp_h = H;
        if (st.is_io) {
            pc[4] = sy0;
            pc[5] = full_H;
            pc[6] = crop_y0;
            pc[7] = crop_y1;
            pc_bytes = 32;
            if (st.is_tail && full_H > 0 && crop_y1 < disp_h) disp_h = crop_y1;
        }
        gx = (uint32_t)((W + d.tile_w - 1) / d.tile_w);
        gy = (uint32_t)((disp_h + d.tile_h - 1) / d.tile_h);
    }
    vkCmdPushConstants(cb, dev_.pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    step_barrier(cb);
}

bool Executor::record(VkCommandBuffer cb, int w, int h) const
{
    if (w > in_w() || h > in_h() || grid_.mismatch(w, h, u_)) return false;
    const int W = w / u_, H = h / u_;
    if (strip_h_ <= 0 || H <= buf_H_) {
        for (const Step &st : steps_) record_step(cb, st, st.variant, W, H);
        return true;
    }
    for (int y0 = 0; y0 < H; y0 += strip_h_) {
        const int y1 = y0 + strip_h_ < H ? y0 + strip_h_ : H;
        const int sy0 = y0 > strip_halo_ ? y0 - strip_halo_ : 0;
        const int sy1 = y1 + strip_halo_ < H ? y1 + strip_halo_ : H;
        const int sh = sy1 - sy0;
        const int crop_y0 = y0 - sy0;
        const int crop_y1 = y1 - sy0;
        for (const Step &st : steps_) record_step(cb, st, st.variant, W, sh, sy0, H, crop_y0, crop_y1);
    }
    return true;
}

bool Executor::run(int w, int h, std::string *why) const
{
    VkCommandBuffer cb = dev_.begin();
    compute_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    const bool ok = record(cb, w, h);
    compute_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT);
    if (!dev_.submit_wait(cb, why)) return false;
    if (!ok && why) *why = "unsupported input size";
    return ok;
}

std::string Executor::profile() const
{
    const double tick_ns = dev_.info().timestamp_ns;
    if (tick_ns <= 0 || steps_.empty()) return {};
    const uint32_t n = (uint32_t)steps_.size();
    const int nstrips = (strip_h_ > 0 && H_ > buf_H_) ? (H_ + strip_h_ - 1) / strip_h_ : 1;
    const uint32_t total_steps = n * (uint32_t)nstrips;
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = total_steps + 1;
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(dev_.device(), &qpi, nullptr, &qp) != VK_SUCCESS) return {};
    std::string why;
    // warm up first so GPU clocks are boosted
    {
        VkCommandBuffer cb = dev_.begin();
        for (int k = 0; k < 5; k++) record(cb, in_w(), in_h());
        dev_.submit_wait(cb, &why);
    }
    VkCommandBuffer cb = dev_.begin();
    vkCmdResetQueryPool(cb, qp, 0, total_steps + 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    uint32_t q = 0;
    if (nstrips == 1) {
        for (uint32_t i = 0; i < n; i++) {
            record_step(cb, steps_[i], steps_[i].variant, W_, H_);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, ++q);
        }
    } else {
        for (int y0 = 0; y0 < H_; y0 += strip_h_) {
            const int y1 = y0 + strip_h_ < H_ ? y0 + strip_h_ : H_;
            const int sy0 = y0 > strip_halo_ ? y0 - strip_halo_ : 0;
            const int sy1 = y1 + strip_halo_ < H_ ? y1 + strip_halo_ : H_;
            const int sh = sy1 - sy0;
            const int crop_y0 = y0 - sy0;
            const int crop_y1 = y1 - sy0;
            for (uint32_t i = 0; i < n; i++) {
                record_step(cb, steps_[i], steps_[i].variant, W_, sh, sy0, H_, crop_y0, crop_y1);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, ++q);
            }
        }
    }
    std::string out;
    if (dev_.submit_wait(cb, &why)) {
        std::vector<uint64_t> ts(total_steps + 1, 0);
        vkGetQueryPoolResults(dev_.device(), qp, 0, total_steps + 1, ts.size() * 8, ts.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        std::map<std::string, std::pair<int, double>> by_mod;
        double total = 0;
        for (uint32_t qi = 0; qi < total_steps; qi++) {
            const double ms = (double)(ts[qi + 1] - ts[qi]) * tick_ns * 1e-6;
            total += ms;
            auto &e = by_mod[steps_[qi % n].disp[steps_[qi % n].variant].module];
            e.first++;
            e.second += ms;
        }
        char buf[192];
        for (const auto &kv : by_mod) {
            std::snprintf(buf, sizeof buf, "  %-42s x%3d  %7.3f ms (%5.3f each)\n", kv.first.c_str(), kv.second.first,
                          kv.second.second, kv.second.second / kv.second.first);
            out += buf;
        }
        std::snprintf(buf, sizeof buf, "  total %.3f ms (%d strips)\n", total, nstrips);
        out += buf;
    }
    vkDestroyQueryPool(dev_.device(), qp, nullptr);
    return out;
}

}  // namespace ajivk
