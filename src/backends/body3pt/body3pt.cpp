#include "body3pt.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <unordered_map>

#include "common/json.h"

namespace fht {

namespace {

constexpr uint64_t kMask64 = ~uint64_t(0);

int64_t s64(uint64_t v) { return static_cast<int64_t>(v); }
int32_t s32(uint64_t v) { return static_cast<int32_t>(v & 0xffffffff); }

uint32_t f32_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}
float bits_f32(uint32_t b) {
    float v;
    std::memcpy(&v, &b, 4);
    return v;
}

// Port of model_d0_ref._u16_ref (HTP requantize helper).
uint64_t u16_ref(uint64_t a2, uint64_t a3, int32_t bias, int16_t exp, int16_t shape, uint64_t arg7,
                 uint64_t arg8, uint64_t arg9 = 1, uint64_t arg10 = 1, uint64_t arg11 = 0, uint64_t arg12 = 0,
                 uint64_t arg13 = 0, uint64_t arg14 = 8, uint64_t arg15 = 0) {
    uint64_t rsi = a2 & kMask64;
    uint64_t rdx = a3 & kMask64;
    int32_t rcx = bias;
    int16_t r8 = exp;
    int16_t r9 = shape;
    uint64_t r13 = arg12 & 0xffff;
    uint64_t r14 = arg10 & 0xffff;
    uint64_t v0 = static_cast<uint64_t>((s64(rdx) >> 8) + s64(rsi) + rcx);
    uint64_t v;
    uint32_t e;
    uint64_t rsi_val;
    if (arg13 & 0xffff) {
        uint64_t v_extra = ((v0 << 8) & kMask64) | (rdx & 0xff);
        if (r8 >= 9) {
            v = v_extra;
            e = static_cast<uint32_t>((r8 - 8) & 0xffff);
        } else {
            v = v0;
            e = static_cast<uint32_t>(r8 & 0xffff);
        }
        rsi_val = v_extra;
    } else {
        v = v0;
        e = static_cast<uint32_t>(r8 & 0xffff);
        rsi_val = v0;
    }
    const uint64_t maskA = 0x7ffffff00ULL;
    const uint64_t maskB = 0x7ffffff80ULL;
    uint64_t rax = (s64(rsi_val) < 0) ? maskA : maskB;
    if (r9 != 3) rax = maskB;
    if (r9 > 3) rax = maskA;
    uint64_t rdxm = (s64(rsi_val) >= 0) ? rax : maskB;
    uint32_t sh = e & 63;
    uint64_t rbp = (v << sh) & kMask64;
    uint64_t rbx = rbp >> 33;
    uint64_t c1 = (rbx != 0) ? 1 : 0;
    uint64_t d1 = (rbx >= 0x7fffffffULL) ? 1 : 0;
    uint64_t rcxv = (s64(rsi_val) < 0) ? (d1 << 33) : (c1 << 33);
    uint64_t rdi = ((static_cast<uint64_t>(s64(rsi_val) >> 29) & 0x400000000ULL) |
                    (rbp & 0x1ffffff00ULL) | rcxv);
    if (((r13 | r14) & 0xffff) == 0 && rdi != 0) rdi |= 0x80;
    if (r9 != 7) rdxm = rax;
    rdxm &= rdi;
    uint64_t rax2 = (rdxm << 29) & kMask64;
    int64_t rdi2 = s64(rax2) >> 36;
    if (r9 >= 1 && r9 <= 7) {
        if (r9 == 1) {
            rdi2 &= (rdi2 >> 63);
        } else if (r9 == 2) {
            if (rdi2 <= 0) rdi2 = 0;
        } else if (r9 == 3) {
            if (rdxm == 0)
                rdi2 = 0;
            else
                rdi2 ^= (s64(rax2) >> 63);
        } else if (r9 == 4) {
            rdi2 = (rsi_val == 0) ? 0 : ~rdi2;
        } else if (r9 == 5) {
            rdi2 = (~rdi2) & (s64(rsi_val) >> 63);
        } else if (r9 == 6) {
            rdi2 = ~rdi2;
            if (s64(rsi_val) <= 0) rdi2 = 0;
        } else if (r9 == 7) {
            if (rsi_val == 0) {
                rdi2 = 0;
            } else {
                rdi2 ^= (s64(rax2) >> 63);
                rdi2 = ~rdi2;
            }
        }
    }
    uint64_t rdi3 = (static_cast<uint64_t>(rdi2) << 7) & kMask64;
    uint64_t esi = rdi3 & 0x7fffff80ULL;
    uint64_t rsi2 = ((arg11 & 0xffff) == 0) ? rdi3 : esi;
    uint32_t shc = static_cast<uint32_t>((20 - (arg14 & 0xff)) & 63);
    uint64_t a_u = (static_cast<uint64_t>(static_cast<int64_t>(s32(arg7))) << shc) & kMask64;
    int64_t a_s = static_cast<int64_t>(a_u);
    int64_t rsi2_s = static_cast<int64_t>(rsi2);
    __int128 prod = static_cast<__int128>(a_s) * static_cast<__int128>(rsi2_s);
    __int128 total;
    if (arg15 & 0xffff) {
        uint64_t bval = (static_cast<uint64_t>(arg8 & 0xffffffffULL) << 44) & kMask64;
        total = 2 * prod + static_cast<__int128>(bval);
    } else {
        uint64_t bval_u = (static_cast<uint64_t>(arg8 & 0xffffffffULL) << 47) & kMask64;
        __int128 bval = static_cast<__int128>(static_cast<int64_t>(bval_u));
        total = 2 * prod + bval;
    }
    // Python masks to 128 bits then interprets signed; __int128 does that naturally.
    __int128 total_s = total;
    int64_t res = static_cast<int64_t>(total_s >> 40);
    if (arg9 & 0xffff) {
        if (res < 0) return 0;
        if (res > 0xffffff) return 0xffffff;
        return static_cast<uint64_t>(res) & 0xffffffffULL;
    }
    return static_cast<uint64_t>(res) & 0xffffffULL;
}

uint32_t conv_ref(int64_t acc_lo, int64_t acc_hi, uint32_t lo_word, int32_t hi_word) {
    uint32_t lo = lo_word;
    int32_t hi = hi_word;
    uint32_t exp = (lo >> 10) & 0x1f;
    uint32_t shape = (((lo >> 15) & 1) << 2) | ((lo >> 17) & 3);
    uint32_t ecx = (lo >> 6) & 0x400;
    uint32_t edi = ((lo & 0x3ff) | ecx);
    edi = ((edi << 1) | (lo >> 31)) & 0xffffffff;
    edi = (edi << 8) & 0xffffffff;
    uint32_t r10 = (edi | ((lo >> 23) & 0xff)) & 0xffffffff;
    r10 ^= 0x80000;
    uint32_t arg8 = (lo >> 22) & 1;
    uint64_t v = u16_ref(static_cast<uint64_t>(acc_hi), static_cast<uint64_t>(acc_lo), hi,
                         static_cast<int16_t>(exp), static_cast<int16_t>(shape), r10, arg8);
    return static_cast<uint32_t>(v >> 8);
}

uint16_t quantize_u16(float x, int32_t zp, float scale) {
    float inv = 1.0f / scale;
    float y = x * inv;
    double ay = std::fabs(static_cast<double>(y));
    double qd = std::floor(ay + 0.5);
    int64_t q = static_cast<int64_t>(qd);
    if (y < 0.0f) q = -q;
    int64_t i = q + static_cast<int64_t>(zp);
    if (i < INT32_MIN) i = INT32_MIN;
    if (i > INT32_MAX) i = INT32_MAX;
    if (i < 0) i = 0;
    if (i > 65535) i = 65535;
    return static_cast<uint16_t>(i);
}

struct MulShift {
    int64_t a_mult, b_mult, shift, bias;
};

int64_t sf2uw(float v) {
    if (!std::isfinite(v) || v <= 0.0f) return 0;
    double r = std::nearbyint(static_cast<double>(v));
    return static_cast<int64_t>(r);
}

MulShift mul_shift_params(float scaleA, float scaleB, float out_scale, int32_t zpA, int32_t zpB, int32_t out_zp,
                          int param4) {
    float out_recip = 1.0f / out_scale;
    float ratioA = scaleA * 1.0f * out_recip;
    float ratioB = scaleB * 1.0f * out_recip;
    float m = std::max(ratioA, ratioB);
    uint32_t bits = f32_bits(m * 1.00004f);
    int k = std::max(static_cast<int>((bits >> 23) & 0xff) - 126, -1);
    int shift = 14 - k;
    uint32_t pow2_bits = 0x47000000u - static_cast<uint32_t>(k * (1 << 23));
    float pow2 = std::fabs(bits_f32(pow2_bits));
    int64_t A_mult = std::min<int64_t>(0x7fff, sf2uw(ratioA * pow2));
    int64_t B_mult = std::min<int64_t>(0x7fff, sf2uw(ratioB * pow2));
    int64_t bias;
    if (param4 == 0) {
        bias = (static_cast<int64_t>(out_zp) << shift) -
               ((A_mult * static_cast<int64_t>(zpA) + B_mult * static_cast<int64_t>(zpB)) >> 1);
    } else {
        bias = (static_cast<int64_t>(out_zp) << shift) -
               ((A_mult * static_cast<int64_t>(zpA) - B_mult * static_cast<int64_t>(zpB)) >> 1);
    }
    return {A_mult, B_mult, shift, bias};
}

uint16_t add_u16_elem(uint16_t A, uint16_t B, const MulShift& p) {
    uint64_t S = static_cast<uint64_t>(p.a_mult) * A + static_cast<uint64_t>(p.b_mult) * B;
    uint64_t t = S >> 1;
    int64_t u = static_cast<int64_t>(t) + p.bias;
    if (u < INT32_MIN) u = INT32_MIN;
    if (u > INT32_MAX) u = INT32_MAX;
    int64_t r;
    if (p.shift > 0) {
        r = (u + (int64_t(1) << (p.shift - 1))) >> p.shift;
    } else {
        r = u;
    }
    if (r < 0) r = 0;
    if (r > 65535) r = 65535;
    return static_cast<uint16_t>(r);
}

struct BlobRef {
    size_t off = 0;
    size_t n = 0;
};

size_t num_elems(const std::vector<int>& dims) {
    size_t n = 1;
    for (int d : dims) n *= static_cast<size_t>(d < 0 ? 0 : d);
    return n;
}


struct TensorMeta {
    std::string fmt;
    int32_t zp = 0;
    float scale = 1.0f;
    std::vector<int> shape;
    std::vector<int> raw;
    std::vector<int> eff;
    std::vector<int> blocks;
    int alias = -1;
    bool is_float = false;
};

struct Op {
    std::string type;
    int in = -1, out = -1, a = -1, b = -1;
    std::vector<int> ins;
    int cout = 0, cin_use = 0;
    BlobRef w, lo, hi, lut_ref;
    std::vector<int> perm, indices, offsets, shape;
    int axis = 0;
    int byte2 = 0, byte4 = 0;
};

struct Graph {
    std::vector<TensorMeta> meta;
    int nblocks = 0;
    BlobRef block_init;
    std::vector<Op> ops;
    std::vector<uint16_t> blocks;       // nblocks * 1024
    std::vector<std::vector<uint16_t>> u16buf;
    std::vector<std::vector<float>> f32buf;
    std::vector<int> canon_map;
    std::vector<uint8_t> u16_valid;

    const TensorMeta& tm(int s) const { return meta.at(static_cast<size_t>(s)); }
    int canon(int s) const { return canon_map.at(static_cast<size_t>(s)); }
    std::vector<uint16_t>& ubuf(int s) { return u16buf.at(static_cast<size_t>(canon(s))); }
    std::vector<float>& fbuf(int s) { return f32buf.at(static_cast<size_t>(canon(s))); }
};

uint32_t read_le32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

}  // namespace

struct Body3PTModel::Impl {
    std::vector<uint8_t> file;
    const uint8_t* blob = nullptr;
    size_t blob_len = 0;
    int time_window = 27;
    int n_features = 27;
    int n_joints = 3;
    int head_offset = 0;
    std::vector<uint8_t> rot_mask;
    std::vector<int> sg1_x_indices;
    std::vector<float> mean, stdv;
    std::vector<float> w_ih, w_hh, lstm_bias;
    std::vector<float> w_conv, b_conv;
    Graph sg0, sg1;
    int sg0_in = 5, sg0_out = 168;
    int sg1_in_h = 14, sg1_in_x = 11;
    int sg1_contact = 239, sg1_hip = 240, sg1_root_t = 188, sg1_root_r = 190, sg1_feat = 170;

    const float* f32_at(BlobRef r) const { return reinterpret_cast<const float*>(blob + r.off); }
    const int8_t* i8_at(BlobRef r) const { return reinterpret_cast<const int8_t*>(blob + r.off); }
    const uint32_t* u32_at(BlobRef r) const { return reinterpret_cast<const uint32_t*>(blob + r.off); }
    const int32_t* i32_at(BlobRef r) const { return reinterpret_cast<const int32_t*>(blob + r.off); }
    const uint16_t* u16_at(BlobRef r) const { return reinterpret_cast<const uint16_t*>(blob + r.off); }

    void reset_graph(Graph& g) {
        g.blocks.assign(static_cast<size_t>(g.nblocks) * 1024, 0);
        if (g.nblocks > 0 && g.block_init.n > 0) {
            const uint16_t* init = u16_at(g.block_init);
            std::memcpy(g.blocks.data(), init, g.block_init.n * sizeof(uint16_t));
        }
        for (auto& v : g.u16buf) std::fill(v.begin(), v.end(), 0);
    }

    void get_ch_logical(Graph& g, int slot, std::vector<uint16_t>& out) const {
        const TensorMeta& t = g.tm(slot);
        int N = t.raw[0], H = t.raw[1], W = t.raw[2], C = t.raw[3];
        (void)N; (void)H; (void)W; (void)C;
        int Hp = t.eff[1], Wp = t.eff[2], Cp = t.eff[3];
        int Nn = t.eff[0];
        int Hblk = Hp / 8, Wblks = Wp / 4, Cblks = Cp / 32;
        out.assign(static_cast<size_t>(Nn) * Hp * Wp * Cp, 0);
        size_t nb = static_cast<size_t>(Nn) * Hblk * Wblks * Cblks;
        if (t.blocks.size() != nb) return;  // invalid; caller asserts elsewhere
        for (int n = 0; n < Nn; ++n)
            for (int hb = 0; hb < Hblk; ++hb)
                for (int wb = 0; wb < Wblks; ++wb)
                    for (int cb = 0; cb < Cblks; ++cb) {
                        size_t bi = ((static_cast<size_t>(n) * Hblk + hb) * Wblks + wb) * Cblks + cb;
                        int bid = t.blocks[bi];
                        const uint16_t* blk = g.blocks.data() + static_cast<size_t>(bid) * 1024;
                        for (int h = 0; h < 8; ++h)
                            for (int w4 = 0; w4 < 4; ++w4)
                                for (int c = 0; c < 32; ++c) {
                                    int hh = hb * 8 + h, ww = wb * 4 + w4, cc = cb * 32 + c;
                                    out[((static_cast<size_t>(n) * Hp + hh) * Wp + ww) * Cp + cc] =
                                        blk[(h * 4 + w4) * 32 + c];
                                }
                    }
    }

    void get_ch_raw(Graph& g, int slot, std::vector<uint16_t>& out) const {
        const TensorMeta& t = g.tm(slot);
        int N = t.raw[0], H = t.raw[1], W = t.raw[2], C = t.raw[3];
        int Hp = t.eff[1], Wp = t.eff[2], Cp = t.eff[3];
        std::vector<uint16_t> eff;
        get_ch_logical(g, slot, eff);
        out.assign(static_cast<size_t>(N) * H * W * C, 0);
        for (int n = 0; n < N; ++n)
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                    for (int c = 0; c < C; ++c)
                        out[((static_cast<size_t>(n) * H + h) * W + w) * C + c] =
                            eff[((static_cast<size_t>(n) * Hp + h) * Wp + w) * Cp + c];
    }

    // arr is logical [N,Hp,Wp,Cp] padded shape (size = product(eff)).
    void write_ch(Graph& g, int slot, const std::vector<uint16_t>& arr) const {
        const TensorMeta& t = g.tm(slot);
        int N = t.eff[0], Hp = t.eff[1], Wp = t.eff[2], Cp = t.eff[3];
        int Hblk = Hp / 8, Wblks = Wp / 4, Cblks = Cp / 32;
        size_t nb = static_cast<size_t>(N) * Hblk * Wblks * Cblks;
        if (t.blocks.size() != nb) return;
        for (int n = 0; n < N; ++n)
            for (int hb = 0; hb < Hblk; ++hb)
                for (int wb = 0; wb < Wblks; ++wb)
                    for (int cb = 0; cb < Cblks; ++cb) {
                        size_t bi = ((static_cast<size_t>(n) * Hblk + hb) * Wblks + wb) * Cblks + cb;
                        int bid = t.blocks[bi];
                        uint16_t* blk = g.blocks.data() + static_cast<size_t>(bid) * 1024;
                        for (int h = 0; h < 8; ++h)
                            for (int w4 = 0; w4 < 4; ++w4)
                                for (int c = 0; c < 32; ++c) {
                                    int hh = hb * 8 + h, ww = wb * 4 + w4, cc = cb * 32 + c;
                                    blk[(h * 4 + w4) * 32 + c] =
                                        arr[((static_cast<size_t>(n) * Hp + hh) * Wp + ww) * Cp + cc];
                                }
                    }
    }

    // Copy a raw [N,H,W,C] array into the valid region of a padded logical eff array.
    static void raw_into_eff(const std::vector<int>& raw, const std::vector<int>& eff, const uint16_t* src,
                             std::vector<uint16_t>& dst) {
        int N = raw[0], H = raw[1], W = raw[2], C = raw[3];
        int Hp = eff[1], Wp = eff[2], Cp = eff[3];
        dst.assign(static_cast<size_t>(N) * Hp * Wp * Cp, 0);
        for (int n = 0; n < N; ++n)
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                    for (int c = 0; c < C; ++c)
                        dst[((static_cast<size_t>(n) * Hp + h) * Wp + w) * Cp + c] =
                            src[((static_cast<size_t>(n) * H + h) * W + w) * C + c];
    }

    void run_conv(Graph& g, const Op& op) {
        const TensorMeta& ti = g.tm(op.in);
        const TensorMeta& to = g.tm(op.out);
        int Hp_in = ti.eff[1], Wp_in = ti.eff[2], Cp_in = ti.eff[3];
        int Nin = ti.eff[0];
        std::vector<uint16_t> act;
        get_ch_logical(g, op.in, act);
        int N = to.raw[0], H = to.raw[1], W = to.raw[2], Cout = op.cout;
        int Hp = to.eff[1], Wp = to.eff[2], Cp = to.eff[3];
        std::vector<uint16_t> out(static_cast<size_t>(to.eff[0]) * Hp * Wp * Cp, 0);
        int cin_use = op.cin_use;
        const int8_t* Wmat = i8_at(op.w);
        const uint32_t* lo = u32_at(op.lo);
        const int32_t* hi = i32_at(op.hi);
        std::vector<uint16_t> padded;
        const uint16_t* actp = act.data();
        int act_c = Cp_in;
        if (Cp_in < cin_use) {
            int rows = Nin * Hp_in * Wp_in;
            padded.assign(static_cast<size_t>(rows) * cin_use, 0);
            for (int r = 0; r < rows; ++r)
                std::memcpy(padded.data() + static_cast<size_t>(r) * cin_use,
                            act.data() + static_cast<size_t>(r) * Cp_in,
                            static_cast<size_t>(Cp_in) * sizeof(uint16_t));
            actp = padded.data();
            act_c = cin_use;
        }
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    const uint16_t* row = actp + ((static_cast<size_t>(n) * Hp_in + h) * Wp_in + w) * act_c;
                    uint16_t* dst = out.data() + ((static_cast<size_t>(n) * Hp + h) * Wp + w) * Cp;
                    for (int co = 0; co < Cout; ++co) {
                        const int8_t* wr = Wmat + static_cast<size_t>(co) * cin_use;
                        int64_t acc_lo = 0, acc_hi = 0;
                        for (int ci = 0; ci < cin_use; ++ci) {
                            uint16_t q = (ci < Cp_in) ? row[ci] : 0;
                            int32_t wv = wr[ci];
                            acc_lo += static_cast<int64_t>(wv) * (q & 0xff);
                            acc_hi += static_cast<int64_t>(wv) * (q >> 8);
                        }
                        dst[co] = static_cast<uint16_t>(conv_ref(acc_lo, acc_hi, lo[co], hi[co]));
                    }
                }
            }
        }
        write_ch(g, op.out, out);
    }

    void run_transpose(Graph& g, const Op& op) {
        const TensorMeta& ti = g.tm(op.in);
        std::vector<int> in_dims = ti.shape;
        std::vector<int> perm = op.perm;
        int nd = static_cast<int>(in_dims.size());
        std::vector<int> out_dims(nd);
        for (int i = 0; i < nd; ++i) out_dims[i] = in_dims[perm[i]];
        std::vector<uint16_t> out(num_elems(out_dims), 0);
        const std::vector<uint16_t>& x = g.ubuf(op.in);
        int maxd = nd;
        std::vector<size_t> in_stride(maxd, 1), out_stride(maxd, 1);
        for (int i = nd - 2; i >= 0; --i) in_stride[i] = in_stride[i + 1] * in_dims[i + 1];
        for (int i = nd - 2; i >= 0; --i) out_stride[i] = out_stride[i + 1] * out_dims[i + 1];
        size_t total = out.size();
        std::vector<int> idx(nd, 0);
        for (size_t oi = 0; oi < total; ++oi) {
            size_t ii = 0;
            for (int d = 0; d < nd; ++d) {
                int src_d = perm[d];
                ii += static_cast<size_t>(idx[d]) * in_stride[src_d];
            }
            out[oi] = x[ii];
            for (int d = nd - 1; d >= 0; --d) {
                if (++idx[d] < out_dims[d]) break;
                idx[d] = 0;
            }
        }
        g.ubuf(op.out) = std::move(out);
    }

    void run_gather(Graph& g, const Op& op) {
        const TensorMeta& ti = g.tm(op.in);
        std::vector<int> in_dims = ti.shape;
        int nd = static_cast<int>(in_dims.size());
        int axis = op.axis;
        if (axis < 0) axis += nd;
        std::vector<int> out_dims = in_dims;
        out_dims[axis] = static_cast<int>(op.indices.size());
        std::vector<uint16_t> out(num_elems(out_dims), 0);
        const std::vector<uint16_t>& x = g.ubuf(op.in);
        std::vector<size_t> in_stride(nd, 1);
        for (int i = nd - 2; i >= 0; --i) in_stride[i] = in_stride[i + 1] * in_dims[i + 1];
        std::vector<size_t> out_stride(nd, 1);
        for (int i = nd - 2; i >= 0; --i) out_stride[i] = out_stride[i + 1] * out_dims[i + 1];
        std::vector<int> idx(nd, 0);
        for (size_t oi = 0; oi < out.size(); ++oi) {
            size_t ii = 0;
            for (int d = 0; d < nd; ++d) {
                int iv = idx[d];
                if (d == axis) {
                    int ii2 = op.indices[iv];
                    if (ii2 < 0) ii2 += in_dims[d];
                    ii += static_cast<size_t>(ii2) * in_stride[d];
                } else {
                    ii += static_cast<size_t>(iv) * in_stride[d];
                }
            }
            out[oi] = x[ii];
            for (int d = nd - 1; d >= 0; --d) {
                if (++idx[d] < out_dims[d]) break;
                idx[d] = 0;
            }
        }
        g.ubuf(op.out) = std::move(out);
    }

    void run_slicepad(Graph& g, const Op& op) {
        const TensorMeta& ti = g.tm(op.in);
        std::vector<int> in_dims = ti.shape;
        std::vector<int> shp = op.shape;
        int nd = static_cast<int>(shp.size());
        std::vector<uint16_t> out(num_elems(shp), 0);
        const std::vector<uint16_t>& x = g.ubuf(op.in);
        std::vector<int> lo(nd), hi(nd);
        bool ok = true;
        for (int d = 0; d < nd; ++d) {
            int o = op.offsets[d];
            int n = shp[d];
            lo[d] = std::max(0, o);
            hi[d] = std::min(in_dims[d], o + n);
            if (hi[d] <= lo[d]) ok = false;
        }
        if (!ok) {
            g.ubuf(op.out) = std::move(out);
            return;
        }
        std::vector<size_t> in_stride(nd, 1), out_stride(nd, 1);
        for (int i = nd - 2; i >= 0; --i) in_stride[i] = in_stride[i + 1] * in_dims[i + 1];
        for (int i = nd - 2; i >= 0; --i) out_stride[i] = out_stride[i + 1] * shp[i + 1];
        std::vector<int> idx(nd, 0);
        int total = 1;
        for (int d = 0; d < nd; ++d) total *= (hi[d] - lo[d]);
        for (int c = 0; c < total; ++c) {
            size_t ii = 0, oi = 0;
            for (int d = 0; d < nd; ++d) {
                int v = idx[d] + lo[d];
                int ov = v - op.offsets[d];
                ii += static_cast<size_t>(v) * in_stride[d];
                oi += static_cast<size_t>(ov) * out_stride[d];
            }
            out[oi] = x[ii];
            for (int d = nd - 1; d >= 0; --d) {
                if (++idx[d] < (hi[d] - lo[d])) break;
                idx[d] = 0;
            }
        }
        g.ubuf(op.out) = std::move(out);
    }

    void run_concat(Graph& g, const Op& op) {
        std::vector<std::vector<int>> dims;
        int nd = 0;
        for (int s : op.ins) {
            dims.push_back(g.tm(s).shape);
            nd = static_cast<int>(dims.back().size());
        }
        int axis = op.axis;
        if (axis < 0) axis += nd;
        std::vector<int> out_dims = dims[0];
        int axis_total = 0;
        for (auto& d : dims) axis_total += d[axis];
        out_dims[axis] = axis_total;
        std::vector<uint16_t> out(num_elems(out_dims), 0);
        std::vector<size_t> out_stride(nd, 1);
        for (int i = nd - 2; i >= 0; --i) out_stride[i] = out_stride[i + 1] * out_dims[i + 1];
        int axis_off = 0;
        for (size_t ai = 0; ai < op.ins.size(); ++ai) {
            const std::vector<uint16_t>& x = g.ubuf(op.ins[ai]);
            const std::vector<int>& d = dims[ai];
            std::vector<size_t> in_stride(nd, 1);
            for (int i = nd - 2; i >= 0; --i) in_stride[i] = in_stride[i + 1] * d[i + 1];
            size_t total = x.size();
            std::vector<int> idx(nd, 0);
            for (size_t ii = 0; ii < total; ++ii) {
                size_t oi = 0;
                for (int k = 0; k < nd; ++k) {
                    int v = idx[k];
                    if (k == axis) v += axis_off;
                    oi += static_cast<size_t>(v) * out_stride[k];
                }
                out[oi] = x[ii];
                for (int k = nd - 1; k >= 0; --k) {
                    if (++idx[k] < d[k]) break;
                    idx[k] = 0;
                }
            }
            axis_off += d[axis];
        }
        g.ubuf(op.out) = std::move(out);
    }

    void run_add(Graph& g, const Op& op, bool ch) {
        const TensorMeta& ta = g.tm(op.a);
        const TensorMeta& tb = g.tm(op.b);
        const TensorMeta& to = g.tm(op.out);
        MulShift ms = mul_shift_params(ta.scale, tb.scale, to.scale, ta.zp, tb.zp, to.zp, op.byte4 ? 1 : 0);
        if (!ch) {
            const std::vector<uint16_t>& A = g.ubuf(op.a);
            const std::vector<uint16_t>& B = g.ubuf(op.b);
            std::vector<uint16_t> out(A.size());
            for (size_t i = 0; i < A.size(); ++i) out[i] = add_u16_elem(A[i], B[i], ms);
            g.ubuf(op.out) = std::move(out);
        } else {
            std::vector<uint16_t> A, B;
            get_ch_logical(g, op.a, A);
            get_ch_logical(g, op.b, B);
            std::vector<uint16_t> out(A.size());
            for (size_t i = 0; i < A.size(); ++i) out[i] = add_u16_elem(A[i], B[i], ms);
            write_ch(g, op.out, out);
        }
    }

    bool run_graph(Graph& g, std::string& error) {
        reset_graph(g);
        for (const Op& op : g.ops) {
            if (op.type == "quantize") {
                const TensorMeta& to = g.tm(op.out);
                const std::vector<float>& x = g.fbuf(op.in);
                std::vector<uint16_t> out(num_elems(to.shape), 0);
                size_t n = std::min(x.size(), out.size());
                for (size_t i = 0; i < n; ++i) out[i] = quantize_u16(x[i], to.zp, to.scale);
                g.ubuf(op.out) = std::move(out);
            } else if (op.type == "dequantize") {
                const TensorMeta& ti = g.tm(op.in);
                const TensorMeta& to = g.tm(op.out);
                std::vector<uint16_t> q;
                get_ch_raw(g, op.in, q);
                std::vector<float> out(num_elems(to.shape), 0.0f);
                size_t n = std::min(q.size(), out.size());
                for (size_t i = 0; i < n; ++i)
                    out[i] = static_cast<float>(static_cast<int32_t>(q[i]) - ti.zp) * ti.scale;
                g.fbuf(op.out) = std::move(out);
            } else if (op.type == "ff_f2c") {
                const TensorMeta& to = g.tm(op.out);
                const std::vector<uint16_t>& x = g.ubuf(op.in);
                std::vector<uint16_t> eff;
                raw_into_eff(to.raw, to.eff, x.data(), eff);
                write_ch(g, op.out, eff);
            } else if (op.type == "ff_c2f") {
                std::vector<uint16_t> x;
                get_ch_raw(g, op.in, x);
                g.ubuf(op.out) = std::move(x);
            } else if (op.type == "conv") {
                run_conv(g, op);
            } else if (op.type == "transpose") {
                run_transpose(g, op);
            } else if (op.type == "gather") {
                run_gather(g, op);
            } else if (op.type == "slicepad") {
                run_slicepad(g, op);
            } else if (op.type == "addsub") {
                run_add(g, op, false);
            } else if (op.type == "addtcm") {
                run_add(g, op, true);
            } else if (op.type == "concat") {
                run_concat(g, op);
            } else if (op.type == "flatcopy") {
                const std::vector<uint16_t>& x = g.ubuf(op.in);
                g.ubuf(op.out) = x;
            } else if (op.type == "lut") {
                const std::vector<uint16_t>& x = g.ubuf(op.in);
                const uint16_t* lut = u16_at(op.lut_ref);
                std::vector<uint16_t> out(x.size());
                for (size_t i = 0; i < x.size(); ++i) out[i] = lut[x[i]];
                g.ubuf(op.out) = std::move(out);
            } else if (op.type == "tanh") {
                const TensorMeta& ti = g.tm(op.in);
                const TensorMeta& to = g.tm(op.out);
                std::vector<uint16_t> x;
                get_ch_raw(g, op.in, x);
                std::vector<uint16_t> y(x.size());
                for (size_t i = 0; i < x.size(); ++i) {
                    double xf = static_cast<double>(static_cast<int32_t>(x[i]) - ti.zp) *
                                static_cast<double>(ti.scale);
                    double t = std::tanh(xf);
                    double yy = std::floor((t + 1.0) * 32768.0 + 0.5);
                    if (yy < 0) yy = 0;
                    if (yy > 65535) yy = 65535;
                    y[i] = static_cast<uint16_t>(yy);
                }
                std::vector<uint16_t> eff;
                raw_into_eff(to.raw, to.eff, y.data(), eff);
                write_ch(g, op.out, eff);
            } else {
                error = "unknown op " + op.type;
                return false;
            }
        }
        return true;
    }

    void lstm_step(const float* x, const float* h, const float* c, float* h_new, float* c_new) {
        float g[256];
        for (int row = 0; row < 256; ++row) {
            float acc = lstm_bias[row];
            const float* wi = w_ih.data() + row * 64;
            const float* wh = w_hh.data() + row * 64;
            for (int j = 0; j < 64; ++j) acc += wi[j] * x[j];
            for (int j = 0; j < 64; ++j) acc += wh[j] * h[j];
            g[row] = acc;
        }
        for (int j = 0; j < 64; ++j) {
            float gi = 1.0f / (1.0f + std::exp(-g[j]));
            float gf = 1.0f / (1.0f + std::exp(-g[64 + j]));
            float go = 1.0f / (1.0f + std::exp(-g[128 + j]));
            float gg = std::tanh(g[192 + j]);
            float cn = gf * c[j] + gi * gg;
            float hn = go * std::tanh(cn);
            c_new[j] = cn;
            h_new[j] = hn;
        }
    }

    void apply_rotation_mask(std::vector<float>& x_ft) const {
        for (int j = 0; j < n_joints; ++j) {
            if (j < static_cast<int>(rot_mask.size()) && rot_mask[static_cast<size_t>(j)]) continue;
            int base = j * 9 + 3;
            for (int r = 0; r < 6; ++r)
                for (int t = 0; t < time_window; ++t)
                    x_ft[static_cast<size_t>(base + r) * time_window + t] = 0.0f;
        }
    }

    bool forward_impl(const float* x_ft, bool normalize, float* h, float* c, Body3PTResult& out,
                      std::string& error) {
        // x_ft: [features][time] raw (post-recenter if from window).
        const int N = n_features, T = time_window;
        std::vector<float> norm(x_ft, x_ft + static_cast<size_t>(N) * T);
        if (normalize) {
            apply_rotation_mask(norm);
            for (int f = 0; f < N; ++f)
                for (int t = 0; t < T; ++t) {
                    size_t idx = static_cast<size_t>(f) * T + t;
                    norm[idx] = (norm[idx] - mean[idx]) / (stdv[idx] + 1e-8f);
                }
        }
        // Wrapper T2 = transpose(T1) -> [time][features] row-major, passed to SG0 input.
        std::vector<float> T2(static_cast<size_t>(T) * N);
        for (int t = 0; t < T; ++t)
            for (int f = 0; f < N; ++f) T2[static_cast<size_t>(t) * N + f] = norm[static_cast<size_t>(f) * T + t];
        g_fbuf_set(sg0, sg0_in, T2);
        if (!run_graph(sg0, error)) return false;
        const std::vector<float>& T3 = sg0.fbuf(sg0_out);

        if (T3.size() < 64) {
            error = "SG0 output too small";
            return false;
        }
        float hnew[64], cnew[64];
        lstm_step(T3.data(), h, c, hnew, cnew);
        if (sg1_x_indices.size() != 27) {
            error = "bad SG1 gather indices";
            return false;
        }
        // T19 = [hidden 64] + [gathered features of the last time step] (91 floats).
        std::vector<float> T19(91);
        std::copy(hnew, hnew + 64, T19.begin());
        const float* last_row = T2.data() + static_cast<size_t>(T - 1) * N;
        for (int k = 0; k < 27; ++k) {
            int fi = sg1_x_indices[static_cast<size_t>(k)];
            if (fi < 0 || fi >= N) {
                error = "SG1 gather index out of range";
                return false;
            }
            T19[64 + k] = last_row[fi];
        }
        std::vector<float> T20(T19.begin() + 64, T19.end());
        g_fbuf_set(sg1, sg1_in_h, T19);
        g_fbuf_set(sg1, sg1_in_x, T20);
        if (!run_graph(sg1, error)) return false;
        const std::vector<float>& contact = sg1.fbuf(sg1_contact);
        const std::vector<float>& hip = sg1.fbuf(sg1_hip);
        const std::vector<float>& rt = sg1.fbuf(sg1_root_t);
        const std::vector<float>& rr = sg1.fbuf(sg1_root_r);
        const std::vector<float>& feat = sg1.fbuf(sg1_feat);
        if (contact.size() < 4 || hip.size() < 1 || rt.size() < 3 || rr.size() < 6 || feat.size() < 256) {
            error = "SG1 output size mismatch";
            return false;
        }
        for (int i = 0; i < 4; ++i) out.contact_classif[i] = contact[i];
        out.contact_classif_hip = hip[0];
        for (int i = 0; i < 3; ++i) out.pose[i] = rt[i];
        for (int i = 0; i < 6; ++i) out.pose[3 + i] = rr[i];
        for (int o = 0; o < 60; ++o) {
            float acc = b_conv[o];
            const float* wr = w_conv.data() + o * 256;
            for (int i = 0; i < 256; ++i) acc += wr[i] * feat[i];
            out.pose[9 + o] = acc;
        }
        std::copy(hnew, hnew + 64, out.hidden0);
        std::copy(cnew, cnew + 64, out.hidden1);
        std::copy(hnew, hnew + 64, h);
        std::copy(cnew, cnew + 64, c);
        return true;
    }

    static void g_fbuf_set(Graph& g, int slot, const std::vector<float>& v) {
        g.fbuf(slot) = v;
    }
};

void body3pt_joint_features(float tx_cm, float ty_cm, float tz_cm, float qx, float qy, float qz, float qw,
                            float out[9]) {
    float n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (n < 1e-8f) {
        qx = qy = qz = 0.0f;
        qw = 1.0f;
    } else {
        float inv = 1.0f / n;
        qx *= inv; qy *= inv; qz *= inv; qw *= inv;
    }
    out[0] = tx_cm;
    out[1] = ty_cm;
    out[2] = tz_cm;
    out[3] = 1.0f - 2.0f * (qy * qy + qz * qz);
    out[4] = 2.0f * (qx * qy - qz * qw);
    out[5] = 2.0f * (qx * qz + qy * qw);
    out[6] = 2.0f * (qx * qy + qz * qw);
    out[7] = 1.0f - 2.0f * (qx * qx + qz * qz);
    out[8] = 2.0f * (qy * qz - qx * qw);
}

Body3PTModel::Body3PTModel() : impl_(new Impl()) {}
Body3PTModel::~Body3PTModel() { delete impl_; }

namespace {
BlobRef parse_blob(const json::Value& v) {
    BlobRef r;
    r.off = static_cast<size_t>(v["off"].number(0));
    r.n = static_cast<size_t>(v["n"].number(0));
    return r;
}
std::vector<int> parse_ints(const json::Value& v) {
    std::vector<int> out;
    for (size_t i = 0; i < v.size(); ++i) out.push_back(static_cast<int>(v[i].number(0)));
    return out;
}
bool parse_graph(const json::Value& gv, Graph& g, std::string& error) {
    if (!gv.is_object()) {
        error = "graph is not object";
        return false;
    }
    int maxslot = 0;
    const json::Value& tensors = gv["tensors"];
    for (const auto& kv : tensors.obj) {
        int slot = std::stoi(kv.first);
        maxslot = std::max(maxslot, slot);
    }
    g.meta.assign(maxslot + 1, TensorMeta{});
    g.canon_map.assign(maxslot + 1, -1);
    for (const auto& kv : tensors.obj) {
        int slot = std::stoi(kv.first);
        const json::Value& tv = kv.second;
        TensorMeta& m = g.meta[slot];
        m.fmt = tv["fmt"].string();
        m.zp = static_cast<int32_t>(tv["zp"].number(0));
        m.scale = static_cast<float>(tv["scale"].number(1.0));
        if (tv["shape"].is_array()) m.shape = parse_ints(tv["shape"]);
        if (tv["raw"].is_array()) m.raw = parse_ints(tv["raw"]);
        if (tv["eff"].is_array()) m.eff = parse_ints(tv["eff"]);
        if (tv["blocks"].is_array()) m.blocks = parse_ints(tv["blocks"]);
        if (tv["alias"].is_number()) m.alias = static_cast<int>(tv["alias"].number(-1));
        m.is_float = (m.fmt == "Ff");
    }
    for (int s = 0; s <= maxslot; ++s) {
        if (g.meta[s].fmt.empty()) continue;
        int c = s;
        while (g.meta[c].alias >= 0) c = g.meta[c].alias;
        g.canon_map[s] = c;
    }
    g.nblocks = static_cast<int>(gv["nblocks"].number(0));
    if (gv["block_init"].is_object()) g.block_init = parse_blob(gv["block_init"]);
    g.blocks.assign(static_cast<size_t>(g.nblocks) * 1024, 0);
    g.u16buf.resize(maxslot + 1);
    g.f32buf.resize(maxslot + 1);
    g.u16_valid.assign(maxslot + 1, 0);
    for (int s = 0; s <= maxslot; ++s) {
        if (g.meta[s].fmt.empty()) continue;
        int c = g.canon_map[s];
        if (c != s) continue;
        if (g.meta[s].is_float) {
            size_t n = g.meta[s].shape.empty() ? 0 : num_elems(g.meta[s].shape);
            g.f32buf[s].assign(n, 0.0f);
        } else {
            size_t n = 0;
            if (!g.meta[s].shape.empty()) n = num_elems(g.meta[s].shape);
            g.u16buf[s].assign(n, 0);
        }
    }
    for (int s = 0; s <= maxslot; ++s) {
        if (g.meta[s].fmt.empty()) continue;
        int c = g.canon_map[s];
        if (c == s) continue;
        if (g.meta[c].is_float) {
            if (g.f32buf[c].empty() && !g.meta[s].shape.empty())
                g.f32buf[c].assign(num_elems(g.meta[s].shape), 0.0f);
        } else {
            if (g.u16buf[c].empty() && !g.meta[s].shape.empty())
                g.u16buf[c].assign(num_elems(g.meta[s].shape), 0);
        }
    }
    const json::Value& opsv = gv["ops"];
    for (size_t i = 0; i < opsv.size(); ++i) {
        const json::Value& ov = opsv[i];
        Op op;
        op.type = ov["op"].string();
        if (ov["in"].is_number()) op.in = static_cast<int>(ov["in"].number());
        if (ov["out"].is_number()) op.out = static_cast<int>(ov["out"].number());
        if (ov["a"].is_number()) op.a = static_cast<int>(ov["a"].number());
        if (ov["b"].is_number()) op.b = static_cast<int>(ov["b"].number());
        if (ov["ins"].is_array()) op.ins = parse_ints(ov["ins"]);
        if (ov["cout"].is_number()) op.cout = static_cast<int>(ov["cout"].number());
        if (ov["cin_use"].is_number()) op.cin_use = static_cast<int>(ov["cin_use"].number());
        if (ov["w"].is_object()) op.w = parse_blob(ov["w"]);
        if (ov["lo"].is_object()) op.lo = parse_blob(ov["lo"]);
        if (ov["hi"].is_object()) op.hi = parse_blob(ov["hi"]);
        if (ov["lut"].is_object()) op.lut_ref = parse_blob(ov["lut"]);
        if (ov["perm"].is_array()) op.perm = parse_ints(ov["perm"]);
        if (ov["indices"].is_array()) op.indices = parse_ints(ov["indices"]);
        if (ov["offsets"].is_array()) op.offsets = parse_ints(ov["offsets"]);
        if (ov["shape"].is_array()) op.shape = parse_ints(ov["shape"]);
        if (ov["axis"].is_number()) op.axis = static_cast<int>(ov["axis"].number());
        if (ov["byte2"].is_number()) op.byte2 = static_cast<int>(ov["byte2"].number());
        if (ov["byte4"].is_number()) op.byte4 = static_cast<int>(ov["byte4"].number());
        g.ops.push_back(std::move(op));
    }
    return true;
}
}  // namespace

bool Body3PTModel::load(const std::string& path, std::string& error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = "cannot open model: " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(sz);
    if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz))) {
        error = "cannot read model";
        return false;
    }
    if (sz < 16 || std::memcmp(data.data(), "UFB3", 4) != 0) {
        error = "bad model magic";
        return false;
    }
    uint32_t version = read_le32(data.data() + 4);
    uint32_t json_len = read_le32(data.data() + 8);
    uint32_t blob_len = read_le32(data.data() + 12);
    if (version != 1 || 16ULL + json_len + blob_len > sz) {
        error = "bad model header";
        return false;
    }
    std::string js(reinterpret_cast<const char*>(data.data() + 16), json_len);
    json::Value root;
    std::string jerr;
    if (!json::parse(js, root, jerr)) {
        error = "bad model json: " + jerr;
        return false;
    }
    impl_->file = std::move(data);
    impl_->blob = impl_->file.data() + 16 + json_len;
    impl_->blob_len = blob_len;
    impl_->time_window = static_cast<int>(root["time_window"].number(27));
    impl_->n_features = static_cast<int>(root["n_features"].number(27));
    impl_->n_joints = static_cast<int>(root["n_joints"].number(impl_->n_features / 9));
    impl_->head_offset = static_cast<int>(root["head_offset"].number(0));
    if (impl_->n_joints <= 0 || impl_->n_joints * 9 != impl_->n_features) {
        error = "bad model joint/feature counts";
        return false;
    }
    impl_->rot_mask.assign(static_cast<size_t>(impl_->n_joints), 1);
    if (root["rot_joints"].is_array()) {
        impl_->rot_mask.assign(static_cast<size_t>(impl_->n_joints), 0);
        const json::Value& rj = root["rot_joints"];
        for (size_t i = 0; i < rj.size(); ++i) {
            int j = static_cast<int>(rj[i].number());
            if (j < 0 || j >= impl_->n_joints) {
                error = "bad rot_joints";
                return false;
            }
            impl_->rot_mask[static_cast<size_t>(j)] = 1;
        }
    }
    impl_->sg1_x_indices.clear();
    if (root["sg1_x_indices"].is_array()) {
        const json::Value& gi = root["sg1_x_indices"];
        for (size_t i = 0; i < gi.size(); ++i) impl_->sg1_x_indices.push_back(static_cast<int>(gi[i].number()));
    } else if (impl_->n_features == 27) {
        for (int i = 0; i < 27; ++i) impl_->sg1_x_indices.push_back(i);
    } else {
        error = "model missing sg1_x_indices";
        return false;
    }
    if (impl_->sg1_x_indices.size() != 27) {
        error = "bad sg1_x_indices size";
        return false;
    }
    BlobRef mean_r = parse_blob(root["mean"]);
    BlobRef std_r = parse_blob(root["std"]);
    impl_->mean.assign(impl_->f32_at(mean_r), impl_->f32_at(mean_r) + mean_r.n);
    impl_->stdv.assign(impl_->f32_at(std_r), impl_->f32_at(std_r) + std_r.n);
    const json::Value& lstm = root["lstm"];
    BlobRef wih_r = parse_blob(lstm["w_ih"]);
    BlobRef whh_r = parse_blob(lstm["w_hh"]);
    BlobRef lb_r = parse_blob(lstm["bias"]);
    impl_->w_ih.assign(impl_->f32_at(wih_r), impl_->f32_at(wih_r) + wih_r.n);
    impl_->w_hh.assign(impl_->f32_at(whh_r), impl_->f32_at(whh_r) + whh_r.n);
    impl_->lstm_bias.assign(impl_->f32_at(lb_r), impl_->f32_at(lb_r) + lb_r.n);
    const json::Value& conv = root["conv"];
    BlobRef cw_r = parse_blob(conv["w"]);
    BlobRef cb_r = parse_blob(conv["b"]);
    impl_->w_conv.assign(impl_->f32_at(cw_r), impl_->f32_at(cw_r) + cw_r.n);
    impl_->b_conv.assign(impl_->f32_at(cb_r), impl_->f32_at(cb_r) + cb_r.n);
    const json::Value& io = root["io"];
    impl_->sg0_in = static_cast<int>(io["sg0_in"].number(5));
    impl_->sg0_out = static_cast<int>(io["sg0_out"].number(168));
    impl_->sg1_in_h = static_cast<int>(io["sg1_in_h"].number(14));
    impl_->sg1_in_x = static_cast<int>(io["sg1_in_x"].number(11));
    impl_->sg1_contact = static_cast<int>(io["sg1_contact"].number(239));
    impl_->sg1_hip = static_cast<int>(io["sg1_hip"].number(240));
    impl_->sg1_root_t = static_cast<int>(io["sg1_root_t"].number(188));
    impl_->sg1_root_r = static_cast<int>(io["sg1_root_r"].number(190));
    impl_->sg1_feat = static_cast<int>(io["sg1_feat"].number(170));
    if (!parse_graph(root["graphs"]["SG0"], impl_->sg0, error)) return false;
    if (!parse_graph(root["graphs"]["SG1"], impl_->sg1, error)) return false;
    return true;
}

int Body3PTModel::time_window() const { return impl_->time_window; }
int Body3PTModel::n_features() const { return impl_->n_features; }
int Body3PTModel::n_joints() const { return impl_->n_joints; }
int Body3PTModel::head_offset() const { return impl_->head_offset; }

bool Body3PTModel::forward_window(const float* window_tf, float* h, float* c, Body3PTResult& out,
                                  std::string& error) {
    // window_tf [time][features] -> [features][time] with recenter.
    const int N = impl_->n_features, T = impl_->time_window;
    std::vector<float> x_ft(static_cast<size_t>(N) * T);
    const float* latest = window_tf + static_cast<size_t>(T - 1) * N;
    float head_tx = latest[impl_->head_offset + 0];
    float head_tz = latest[impl_->head_offset + 2];
    for (int f = 0; f < N; ++f)
        for (int t = 0; t < T; ++t) x_ft[static_cast<size_t>(f) * T + t] = window_tf[static_cast<size_t>(t) * N + f];
    for (int j = 0; j < impl_->n_joints; ++j) {
        int base = j * 9;
        for (int t = 0; t < T; ++t) {
            x_ft[static_cast<size_t>(base + 0) * T + t] -= head_tx;
            x_ft[static_cast<size_t>(base + 2) * T + t] -= head_tz;
        }
    }
    return impl_->forward_impl(x_ft.data(), true, h, c, out, error);
}

bool Body3PTModel::forward_features(const float* features_ft, float* h, float* c, Body3PTResult& out,
                                    bool normalize, std::string& error) {
    size_t n = static_cast<size_t>(impl_->n_features) * impl_->time_window;
    std::vector<float> x(features_ft, features_ft + n);
    return impl_->forward_impl(x.data(), normalize, h, c, out, error);
}

Body3PTTracker::Body3PTTracker() = default;
Body3PTTracker::~Body3PTTracker() = default;

void Body3PTTracker::init(Body3PTModel* model, int stride) {
    model_ = model;
    stride_ = stride < 1 ? 1 : stride;
    threshold_ = stride_ - 1;
    counter_ = threshold_;
    time_window_ = model ? model->time_window() : 27;
    n_features_ = model ? model->n_features() : 27;
    n_joints_ = model ? model->n_joints() : 3;
    head_offset_ = model ? model->head_offset() : 0;
    cols_ = time_window_ * stride_;
    buf_.assign(static_cast<size_t>(n_features_) * cols_, 0.0f);
    reset();
}

void Body3PTTracker::reset() {
    std::fill(buf_.begin(), buf_.end(), 0.0f);
    std::fill(h_, h_ + 64, 0.0f);
    std::fill(c_, c_ + 64, 0.0f);
    counter_ = threshold_;
    last_ = Body3PTResult{};
    has_output_ = false;
}

bool Body3PTTracker::push(const float* feat, Body3PTResult& out, std::string& error) {
    if (!model_) {
        error = "tracker not initialized";
        return false;
    }
    for (int f = 0; f < n_features_; ++f) {
        float* row = buf_.data() + static_cast<size_t>(f) * cols_;
        std::memmove(row, row + 1, static_cast<size_t>(cols_ - 1) * sizeof(float));
        row[cols_ - 1] = feat[f];
    }
    if (counter_ >= threshold_) {
        counter_ = 0;
        const int T = time_window_;
        std::vector<float> x_ft(static_cast<size_t>(n_features_) * T);
        for (int f = 0; f < n_features_; ++f) {
            const float* row = buf_.data() + static_cast<size_t>(f) * cols_;
            for (int t = 0; t < T; ++t) {
                int col = (stride_ == 1) ? t : (stride_ * t + 1);
                x_ft[static_cast<size_t>(f) * T + t] = row[col];
            }
        }
        float head_tx = buf_[static_cast<size_t>(head_offset_ + 0) * cols_ + (cols_ - 1)];
        float head_tz = buf_[static_cast<size_t>(head_offset_ + 2) * cols_ + (cols_ - 1)];
        for (int j = 0; j < n_joints_; ++j) {
            int base = j * 9;
            for (int t = 0; t < T; ++t) {
                x_ft[static_cast<size_t>(base + 0) * T + t] -= head_tx;
                x_ft[static_cast<size_t>(base + 2) * T + t] -= head_tz;
            }
        }
        if (!model_->forward_features(x_ft.data(), h_, c_, last_, true, error)) return false;
        has_output_ = true;
        out = last_;
        return true;
    }
    counter_++;
    out = last_;
    return false;
}

void Body3PTExtrapolator::reset() {
    prev_ = Body3PTResult{};
    last_ = Body3PTResult{};
    t_prev_ = 0.0;
    t_last_ = 0.0;
    has_prev_ = false;
    has_last_ = false;
}

void Body3PTExtrapolator::push(double t, const Body3PTResult& result) {
    prev_ = last_;
    t_prev_ = t_last_;
    has_prev_ = has_last_;
    last_ = result;
    t_last_ = t;
    has_last_ = true;
}

Body3PTResult Body3PTExtrapolator::predict(double t) const {
    if (!has_last_) return Body3PTResult{};
    if (!has_prev_ || t_last_ <= t_prev_) return last_;
    double alpha = (t - t_last_) / (t_last_ - t_prev_);
    if (alpha < -0.5) alpha = -0.5;
    if (alpha > 1.0) alpha = 1.0;
    Body3PTResult out = last_;
    for (int i = 0; i < 69; ++i) {
        out.pose[i] = static_cast<float>(last_.pose[i] + alpha * (last_.pose[i] - prev_.pose[i]));
    }
    return out;
}

}  // namespace fht
