#include "backends/cdsp_hmx_backbone.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && defined(__aarch64__)
#include <arm_neon.h>
#include <errno.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "cdsp/cdsp_hmx_protocol.h"
#endif

namespace fht {

#if defined(__linux__) && defined(__aarch64__)

namespace {

// ---- IEEE-754 FP32 <-> FP16 conversion (exact round-to-nearest-even) ----
uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t bits = mant >> shift;
        if ((mant & (round_bit - 1)) || (bits & 1u)) {
            if (mant & round_bit) bits++;
        }
        return static_cast<uint16_t>(sign | bits);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);  // clamp to max finite FP16
    uint32_t bits = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1fffu) > 0x1000u || ((mant & 0x1fffu) == 0x1000u && (bits & 1u))) bits++;
    return static_cast<uint16_t>(sign | bits);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

void dcache_clean_arm64(const void* ptr, size_t len) {
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63);
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + len;
    for (; p < end; p += 64) __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

void dcache_inv_arm64(void* ptr, size_t len) {
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63);
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + len;
    for (; p < end; p += 64) __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

// ---- Process-wide singleton connection to @dsp_service ----
class CdspHmxDevice {
public:
    static CdspHmxDevice& instance() {
        static CdspHmxDevice dev;
        return dev;
    }

    bool ensure_connected(std::string& error) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_) return true;
        return connect_locked(error);
    }

    std::mutex& mutex() { return mu_; }
    uint8_t* cached() { return cached_; }
    uint8_t* uncached() { return uncached_; }

    uint32_t next_gen() { return ++gen_; }

    // Execute a synchronous CDSP HMX command (caller MUST hold mu_).
    bool call_locked(const CdspHmxCtrl& req, CdspHmxCtrl& resp, std::string& error) {
        if (!ready_) {
            error = "CDSP HMX device not connected";
            return false;
        }
        volatile uint32_t* sh = reinterpret_cast<volatile uint32_t*>(uncached_ + CDSP_SHARED_OFF);
        volatile CdspHmxCtrl* ctrl = reinterpret_cast<volatile CdspHmxCtrl*>(uncached_ + CDSP_HMX_CTRL_OFF);

        // Drain any queued incoming "service_notification" messages from @dsp_service so our
        // socket receive buffer never fills up and stalls dsp_service's notification broadcast.
        {
            char drain[256];
            while (recv(sock_fd_, drain, sizeof(drain), MSG_DONTWAIT) > 0) {}
        }

        // Wait for CDSP idle & acquire atomic function lock (1 -> 4)
        bool locked = false;
        for (int tries = 0; tries < 2000; ++tries) {
            if (sh[0] == 1) {
                uint32_t expected = 1;
                if (__atomic_compare_exchange_n(&sh[2], &expected, 4u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    locked = true;
                    break;
                }
            }
            usleep(50);
        }
        if (!locked) {
            error = "timed out acquiring CDSP function lock";
            return false;
        }

        // Write control block (uncached)
        ctrl->proto_ver  = 0;
        ctrl->cmd        = req.cmd;
        ctrl->model_slot = req.model_slot;
        ctrl->n_crops    = req.n_crops;
        ctrl->in_ddr_va  = req.in_ddr_va;
        ctrl->out_ddr_va = req.out_ddr_va;
        ctrl->status     = 0xffffffffu;
        ctrl->elapsed_us = 0;
        ctrl->reserved[0] = req.reserved[0];
        __asm__ volatile("dsb sy" ::: "memory");
        ctrl->magic = CDSP_HMX_REQ_MAGIC;
        __asm__ volatile("dsb sy" ::: "memory");

        // Trigger CDSP via IPCC doorbell
        sh[1] = 1;
        __asm__ volatile("dsb sy" ::: "memory");
        static constexpr char notif[] = "service_notification";
        if (send(sock_fd_, notif, 20, MSG_NOSIGNAL) != 20) {
            sh[1] = 0;
            sh[2] = 1;
            __asm__ volatile("dsb sy" ::: "memory");
            ready_ = false;
            error = "failed to notify @dsp_service";
            return false;
        }

        // Wait for completion (sh[0] == 3) via poll() on @dsp_service IPCC notifications
        // (avoids 100-150 us usleep timer-slack overhead while burning 0% CPU!).
        bool done = false;
        struct pollfd pfd{sock_fd_, POLLIN, 0};
        for (int tries = 0; tries < 2000; ++tries) {  // up to 2 s
            if (sh[0] == 3) { done = true; break; }
            int pr = poll(&pfd, 1, 1);
            if (pr > 0) {
                char drain[256];
                while (recv(sock_fd_, drain, sizeof(drain), MSG_DONTWAIT) > 0) {}
            }
            if (sh[0] == 3) { done = true; break; }
        }

        resp.magic      = ctrl->magic;
        resp.proto_ver  = ctrl->proto_ver;
        resp.status     = ctrl->status;
        resp.elapsed_us = ctrl->elapsed_us;
        resp.hmx_cbcr   = ctrl->hmx_cbcr;
        resp.pll_mode   = ctrl->pll_mode;
        for (int i = 0; i < 5; ++i) resp.reserved[i] = ctrl->reserved[i];

        // Release CDSP back to idle asynchronously: Valve's CDSP polls sh[1]==0 and resets
        // sh[0]=1, sh[2]=1 in the background while ARM64 unpacks output & runs the ONNX head!
        sh[1] = 0;
        __asm__ volatile("dsb sy" ::: "memory");
        {
            char drain[256];
            while (recv(sock_fd_, drain, sizeof(drain), MSG_DONTWAIT) > 0) {}
        }

        if (!done) {
            error = "CDSP HMX call timed out";
            return false;
        }
        if (resp.magic != CDSP_HMX_ACK_MAGIC || resp.proto_ver != CDSP_HMX_PROTO_VER) {
            error = "CDSP is running stock firmware (UmeFrame HMX patch not active; run tools/cdsp_hmx_setup.sh)";
            return false;
        }
        if (resp.status != 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "CDSP HMX kernel returned error %d (CBCR=0x%08x PLL=0x%08x)",
                          static_cast<int32_t>(resp.status), resp.hmx_cbcr, resp.pll_mode);
            error = buf;
            return false;
        }
        return true;
    }

private:
    ~CdspHmxDevice() { close_locked(); }

    void close_locked() {
        if (cached_ && cached_ != MAP_FAILED) munmap(cached_, CDSP_DMABUF_SIZE);
        if (uncached_ && uncached_ != MAP_FAILED) munmap(uncached_, CDSP_DMABUF_SIZE);
        cached_ = nullptr;
        uncached_ = nullptr;
        if (cdsp_fd_ >= 0) close(cdsp_fd_);
        if (adsp_fd_ >= 0) close(adsp_fd_);
        if (sock_fd_ >= 0) close(sock_fd_);
        cdsp_fd_ = adsp_fd_ = sock_fd_ = -1;
        ready_ = false;
    }

    bool connect_locked(std::string& error) {
        close_locked();
        sock_fd_ = socket(AF_UNIX, SOCK_STREAM, 0);
        if (sock_fd_ < 0) {
            error = "socket() failed";
            return false;
        }
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path + 1, "dsp_service", 11);
        socklen_t alen = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + 12);
        if (connect(sock_fd_, reinterpret_cast<struct sockaddr*>(&addr), alen) != 0) {
            error = "cannot connect to @dsp_service (not a Steam Frame or dsp_service stopped)";
            close_locked();
            return false;
        }
        uint32_t req_type = 4;  // CDSP Operations
        if (send(sock_fd_, &req_type, sizeof(req_type), MSG_NOSIGNAL) != 4) {
            error = "failed to send request type to @dsp_service";
            close_locked();
            return false;
        }
        char buf[16] = {};
        struct iovec iov{buf, sizeof(buf)};
        char cbuf[CMSG_SPACE(sizeof(int) * 4)] = {};
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        if (recvmsg(sock_fd_, &msg, 0) < 0) {
            error = "recvmsg from @dsp_service failed";
            close_locked();
            return false;
        }
        int fds[4] = {-1, -1, -1, -1};
        int nfds = 0;
        for (struct cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                nfds = static_cast<int>((cm->cmsg_len - CMSG_LEN(0)) / sizeof(int));
                std::memcpy(fds, CMSG_DATA(cm), static_cast<size_t>(nfds) * sizeof(int));
            }
        }
        if (nfds < 2 || fds[1] < 0) {
            error = "@dsp_service did not return CDSP DMA-BUF fd";
            close_locked();
            return false;
        }
        adsp_fd_ = fds[0];
        cdsp_fd_ = fds[1];
        cached_ = static_cast<uint8_t*>(
            mmap(nullptr, CDSP_DMABUF_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cdsp_fd_, 0));
        uncached_ = static_cast<uint8_t*>(
            mmap(nullptr, CDSP_DMABUF_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cdsp_fd_, 0x80000000ULL));
        if (cached_ == MAP_FAILED || uncached_ == MAP_FAILED) {
            error = "mmap of CDSP 32MB DMA-BUF failed";
            close_locked();
            return false;
        }
        ready_ = true;

        // Ping HMX kernel to verify patch is active & power on 979.2 MHz HMX
        CdspHmxCtrl ping{}, resp{};
        ping.cmd = CDSP_HMX_CMD_PING;
        if (!call_locked(ping, resp, error)) {
            close_locked();
            return false;
        }
        std::fprintf(stderr, "fht-trackerd: cdsp_hmx: connected (proto=%u, CBCR=0x%08x, PLL=0x%08x, init=%u us)\n",
                     resp.proto_ver, resp.hmx_cbcr, resp.pll_mode, resp.elapsed_us);
        return true;
    }

    std::mutex mu_;
    int sock_fd_ = -1, adsp_fd_ = -1, cdsp_fd_ = -1;
    uint8_t* cached_ = nullptr;
    uint8_t* uncached_ = nullptr;
    bool ready_ = false;
    uint32_t gen_ = 0;
};

// ---- NCNN .param parser + HMX WH tile packer ----
struct NcnnLayer {
    std::string type;
    std::string name;
    std::vector<std::string> ins;
    std::vector<std::string> outs;
    std::unordered_map<int, int> attrs;
};

bool parse_ncnn_param(const std::string& path, std::vector<NcnnLayer>& layers, std::string& error) {
    std::ifstream f(path);
    if (!f) {
        error = path + " not found";
        return false;
    }
    std::string line;
    int magic = 0, lc = 0, bc = 0;
    if (!(f >> magic) || magic != 7767517 || !(f >> lc >> bc)) {
        error = path + ": invalid ncnn param header";
        return false;
    }
    std::getline(f, line);
    layers.clear();
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        NcnnLayer L;
        int nin = 0, nout = 0;
        if (!(ss >> L.type >> L.name >> nin >> nout)) continue;
        L.ins.resize(nin);
        L.outs.resize(nout);
        for (int i = 0; i < nin; ++i) ss >> L.ins[i];
        for (int i = 0; i < nout; ++i) ss >> L.outs[i];
        std::string tok;
        while (ss >> tok) {
            auto eq = tok.find('=');
            if (eq == std::string::npos) continue;
            int k = std::atoi(tok.substr(0, eq).c_str());
            int v = std::atoi(tok.substr(eq + 1).c_str());
            L.attrs[k] = v;
        }
        layers.push_back(std::move(L));
    }
    return !layers.empty();
}

// Pack Conv2d weights [Cout, Cin, k, k] (FP32) into HMX WH tiles [Nc, Kt, 2048B] (FP16 2-row-interleaved).
void pack_conv_wh_tiles(uint8_t* dst, const float* w, uint32_t cout, uint32_t cin, uint32_t k) {
    const uint32_t K = cin * k * k;
    const uint32_t Kt = (K + 31u) >> 5;
    const uint32_t Nc = (cout + 31u) >> 5;
    const uint32_t kk = k * k;

    // Build flat FP16 matrix B[K, cout] where row_k = tap * cin + ic (matches pack_ah_block!)
    std::vector<uint16_t> B(static_cast<size_t>(K) * cout, 0);
    for (uint32_t oc = 0; oc < cout; ++oc) {
        for (uint32_t ic = 0; ic < cin; ++ic) {
            for (uint32_t t = 0; t < kk; ++t) {
                uint32_t row_k = t * cin + ic;
                float val = w[(oc * cin + ic) * kk + t];
                B[row_k * cout + oc] = f32_to_f16(val);
            }
        }
    }

    // Tile [Nc][Kt][32x32] with 2-row interleave
    for (uint32_t ct = 0; ct < Nc; ++ct) {
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            uint16_t* tile = reinterpret_cast<uint16_t*>(dst + (ct * Kt + kt) * 2048u);
            std::memset(tile, 0, 2048u);
            uint32_t r0 = kt * 32u;
            uint32_t c0 = ct * 32u;
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                uint32_t re = r0 + rr * 2u;
                uint32_t ro = re + 1u;
                for (uint32_t c = 0; c < 32u; ++c) {
                    uint32_t gc = c0 + c;
                    uint16_t ve = (re < K && gc < cout) ? B[re * cout + gc] : 0;
                    uint16_t vo = (ro < K && gc < cout) ? B[ro * cout + gc] : 0;
                    tile[rr * 64u + 2u * c + 0u] = ve;
                    tile[rr * 64u + 2u * c + 1u] = vo;
                }
            }
        }
    }
}

void pack_conv_bias(uint8_t* dst, const float* bias, uint32_t cout) {
    const uint32_t Nc = (cout + 31u) >> 5;
    for (uint32_t ct = 0; ct < Nc; ++ct) {
        uint32_t* blk = reinterpret_cast<uint32_t*>(dst + ct * 256u);
        std::memset(blk, 0, 256u);
        for (uint32_t c = 0; c < 32u; ++c) {
            uint32_t oc = ct * 32u + c;
            uint16_t b16 = (bias && oc < cout) ? f32_to_f16(bias[oc]) : 0;
            // Verified on Steam Frame HMX: low 16 = scale (0x3c00 = 1.0), high 16 = bias (FP16)
            blk[c] = (static_cast<uint32_t>(b16) << 16) | 0x3c00u;
        }
    }
}

}  // namespace

struct CdspHmxBackbone::Impl {
    std::string param_path;
    std::string bin_path;
    std::vector<NcnnLayer> layers;
    uint32_t model_slot = 0;
    uint32_t uploaded_gen = 0;
    int built_h = 0, built_w = 0;
    int out_c = 0, out_h = 0, out_w = 0;
    // Cached inactive / all-black crop output (same optimization as ncnn Backbone)
    std::mutex black_m;
    std::vector<float> black_feat;
    int black_h = 0, black_w = 0;
    int black_oc = 0, black_oh = 0, black_ow = 0;

    // Compile graph & upload packed FP16 weights for input size (h, w). Called under dev.mutex().
    bool build_and_upload_locked(int in_h, int in_w, std::string& error) {
        auto& dev = CdspHmxDevice::instance();
        std::ifstream bin(bin_path, std::ios::binary);
        if (!bin) {
            error = bin_path + " not found";
            return false;
        }

        // First pass: estimate total weight + bias bytes to choose Slot 0 (<=3MB) vs Slot 1 (<=8.5MB)
        size_t total_wbytes = 0;
        {
            std::unordered_map<std::string, uint32_t> ch_of;
            for (const auto& L : layers) {
                if (L.type == "Input") {
                    ch_of[L.outs[0]] = 1;
                } else if (L.type == "Split") {
                    for (const auto& o : L.outs) ch_of[o] = ch_of[L.ins[0]];
                } else if (L.type == "Convolution") {
                    uint32_t cin = ch_of[L.ins[0]];
                    uint32_t cout = static_cast<uint32_t>(L.attrs.at(0));
                    uint32_t k = static_cast<uint32_t>(L.attrs.at(1));
                    uint32_t Kt = (cin * k * k + 31u) >> 5;
                    uint32_t Nc = (cout + 31u) >> 5;
                    total_wbytes = (total_wbytes + 2047u) & ~size_t(2047);
                    total_wbytes += static_cast<size_t>(Nc) * Kt * 2048u;
                    total_wbytes = (total_wbytes + 255u) & ~size_t(255);
                    total_wbytes += static_cast<size_t>(Nc) * 256u;
                    ch_of[L.outs[0]] = cout;
                } else {
                    if (!L.ins.empty() && !L.outs.empty()) ch_of[L.outs[0]] = ch_of[L.ins[0]];
                }
            }
        }

        uint32_t slot_off = 0, slot_cap = 0;
        if (total_wbytes <= CDSP_SLOT0_SIZE) {
            model_slot = 0;
            slot_off = CDSP_SLOT0_OFF;
            slot_cap = CDSP_SLOT0_SIZE;
        } else if (total_wbytes <= CDSP_SLOT1_SIZE) {
            model_slot = 1;
            slot_off = CDSP_SLOT1_OFF;
            slot_cap = CDSP_SLOT1_SIZE;
        } else {
            error = "model FP16 weights (" + std::to_string(total_wbytes) + " B) exceed CDSP slot capacity";
            return false;
        }

        // Liveness analysis for 3-buffer VTCM allocation (buf0=1.3MB, buf1=1.3MB, buf2=384KB)
        static constexpr size_t kBufCap[3] = {0x14c000u, 0x14c000u, 0x60000u};
        std::unordered_map<std::string, int> last_use;
        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            for (const auto& inp : layers[i].ins) last_use[inp] = i;
        }

        struct BlobInfo { uint32_t buf, h, w, c, nonneg; };
        std::unordered_map<std::string, BlobInfo> blobs;
        int buf_ref[3] = {0, 0, 0};

        auto alloc_buf = [&](size_t bytes, int avoid_a, int avoid_b) -> int {
            for (int b = 0; b < 3; ++b) {
                if (b == avoid_a || b == avoid_b) continue;
                if (buf_ref[b] == 0 && bytes <= kBufCap[b]) return b;
            }
            return -1;
        };

        CdspHmxModelDesc desc{};
        desc.magic = CDSP_MODEL_DESC_MAGIC;
        desc.in_h  = static_cast<uint32_t>(in_h);
        desc.in_w  = static_cast<uint32_t>(in_w);

        uint32_t w_cur = 0;
        uint8_t* w_base = dev.cached() + slot_off;

        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            const auto& L = layers[i];
            if (L.type == "Input") {
                blobs[L.outs[0]] = {0, static_cast<uint32_t>(in_h), static_cast<uint32_t>(in_w), 1, 0};
                buf_ref[0]++;
                continue;
            }
            if (L.type == "Split") {
                BlobInfo bi = blobs.at(L.ins[0]);
                if (last_use[L.ins[0]] == i) buf_ref[bi.buf]--;
                for (const auto& o : L.outs) {
                    blobs[o] = bi;
                    buf_ref[bi.buf]++;
                }
                continue;
            }
            if (L.type == "Convolution") {
                BlobInfo inb = blobs.at(L.ins[0]);
                uint32_t cout = static_cast<uint32_t>(L.attrs.at(0));
                uint32_t k    = static_cast<uint32_t>(L.attrs.at(1));
                uint32_t s    = L.attrs.count(3) ? static_cast<uint32_t>(L.attrs.at(3)) : 1u;
                uint32_t pad  = L.attrs.count(4) ? static_cast<uint32_t>(L.attrs.at(4)) : 0u;
                uint32_t bias_term = L.attrs.count(5) ? static_cast<uint32_t>(L.attrs.at(5)) : 0u;
                uint32_t wlen = static_cast<uint32_t>(L.attrs.at(6));
                uint32_t relu = (L.attrs.count(9) && L.attrs.at(9) == 1) ? 1u : 0u;

                // Read ncnn binary weights: 4-byte tag + wlen floats + (bias_term ? cout floats : 0)
                uint32_t tag = 0;
                bin.read(reinterpret_cast<char*>(&tag), 4);
                if (!bin || tag != 0) {
                    error = bin_path + ": expected FP32 ncnn weights (tag=0), got " + std::to_string(tag);
                    return false;
                }
                std::vector<float> w(wlen);
                bin.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(wlen * sizeof(float)));
                std::vector<float> b;
                if (bias_term) {
                    b.resize(cout);
                    bin.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(cout * sizeof(float)));
                }
                if (!bin) {
                    error = bin_path + ": unexpected EOF at layer " + L.name;
                    return false;
                }

                uint32_t oh = (inb.h + 2u * pad - k) / s + 1u;
                uint32_t ow = (inb.w + 2u * pad - k) / s + 1u;
                uint32_t c_pad = (cout + 31u) & ~31u;
                size_t out_bytes = static_cast<size_t>(oh) * ow * c_pad * 2u;

                // Release dead input BEFORE allocating output? No: Conv reads in_buf while writing out_buf,
                // so out_buf MUST differ from inb.buf!
                if (last_use[L.ins[0]] == i) buf_ref[inb.buf]--;
                int ob = alloc_buf(out_bytes, static_cast<int>(inb.buf), -1);
                if (ob < 0) {
                    error = "VTCM buffer allocation failed at " + L.name;
                    return false;
                }
                buf_ref[ob]++;
                blobs[L.outs[0]] = {static_cast<uint32_t>(ob), oh, ow, cout, relu};

                // Pack FP16 weights & bias into CDSP DMA-BUF
                uint32_t Kt = (inb.c * k * k + 31u) >> 5;
                uint32_t Nc = c_pad >> 5;
                w_cur = (w_cur + 2047u) & ~2047u;
                uint32_t wh_va = CDSP_DDR_BASE + slot_off + w_cur;
                uint32_t wh_sz = Nc * Kt * 2048u;
                if (w_cur + wh_sz > slot_cap) { error = "CDSP weight slot overflow"; return false; }
                pack_conv_wh_tiles(w_base + w_cur, w.data(), cout, inb.c, k);
                w_cur += wh_sz;

                w_cur = (w_cur + 255u) & ~255u;
                uint32_t bias_va = CDSP_DDR_BASE + slot_off + w_cur;
                uint32_t bias_sz = Nc * 256u;
                if (w_cur + bias_sz > slot_cap) { error = "CDSP bias slot overflow"; return false; }
                pack_conv_bias(w_base + w_cur, bias_term ? b.data() : nullptr, cout);
                w_cur += bias_sz;

                if (desc.num_ops >= CDSP_HMX_MAX_OPS) { error = "too many ops"; return false; }
                CdspHmxOp& op = desc.ops[desc.num_ops++];
                op.type        = CDSP_OP_CONV2D;
                op.in_buf      = inb.buf;
                op.out_buf     = static_cast<uint32_t>(ob);
                op.in_h        = inb.h;
                op.in_w        = inb.w;
                op.in_c        = inb.c;
                op.out_h       = oh;
                op.out_w       = ow;
                op.out_c       = cout;
                op.k           = k;
                op.stride      = s;
                op.pad         = pad;
                op.relu        = relu;
                op.wh_ddr_va   = wh_va;
                op.bias_ddr_va = bias_va;
                continue;
            }
            if (L.type == "Pooling") {
                BlobInfo inb = blobs.at(L.ins[0]);
                uint32_t oh = (inb.h + 1u) / 2u;
                uint32_t ow = (inb.w + 1u) / 2u;
                uint32_t c_pad = (inb.c + 31u) & ~31u;
                size_t out_bytes = static_cast<size_t>(oh) * ow * c_pad * 2u;
                if (last_use[L.ins[0]] == i) buf_ref[inb.buf]--;
                int ob = alloc_buf(out_bytes, static_cast<int>(inb.buf), -1);
                if (ob < 0) { error = "VTCM alloc failed at Pooling"; return false; }
                buf_ref[ob]++;
                blobs[L.outs[0]] = {static_cast<uint32_t>(ob), oh, ow, inb.c, inb.nonneg};

                CdspHmxOp& op = desc.ops[desc.num_ops++];
                op.type    = CDSP_OP_MAXPOOL2X2;
                op.in_buf  = inb.buf;
                op.out_buf = static_cast<uint32_t>(ob);
                op.in_h    = inb.h;
                op.in_w    = inb.w;
                op.in_c    = inb.c;
                op.out_h   = oh;
                op.out_w   = ow;
                op.out_c   = inb.c;
                op.relu    = inb.nonneg;  // 1 = non-negative FP16 input -> fast integer vmax!
                continue;
            }
            if (L.type == "BinaryOp") {
                BlobInfo a = blobs.at(L.ins[0]);
                BlobInfo b = blobs.at(L.ins[1]);
                // Fuse immediately following ReLU if present
                uint32_t fuse_relu = 0;
                std::string out_name = L.outs[0];
                if (i + 1 < static_cast<int>(layers.size()) && layers[i + 1].type == "ReLU" &&
                    layers[i + 1].ins[0] == out_name) {
                    fuse_relu = 1;
                    out_name = layers[i + 1].outs[0];
                    ++i;
                }
                if (last_use[L.ins[0]] == (fuse_relu ? i - 1 : i)) buf_ref[a.buf]--;
                if (last_use[L.ins[1]] == (fuse_relu ? i - 1 : i)) buf_ref[b.buf]--;
                // Add+ReLU can run in-place if either input buffer is now free!
                uint32_t c_pad = (a.c + 31u) & ~31u;
                size_t out_bytes = static_cast<size_t>(a.h) * a.w * c_pad * 2u;
                int ob = alloc_buf(out_bytes, -1, -1);
                if (ob < 0) { error = "VTCM alloc failed at Add"; return false; }
                buf_ref[ob]++;
                blobs[out_name] = {static_cast<uint32_t>(ob), a.h, a.w, a.c, fuse_relu};

                CdspHmxOp& op = desc.ops[desc.num_ops++];
                op.type    = CDSP_OP_ADD_RELU;
                op.in_buf  = a.buf;
                op.in_buf2 = b.buf;
                op.out_buf = static_cast<uint32_t>(ob);
                op.out_h   = a.h;
                op.out_w   = a.w;
                op.out_c   = a.c;
                op.relu    = fuse_relu;
                continue;
            }
            if (L.type == "ReLU") {
                // Standalone ReLU (if not fused into Conv or Add)
                BlobInfo a = blobs.at(L.ins[0]);
                blobs[L.outs[0]] = a;
                // Reuse last op if possible, else add-with-self? Never happens in det_v81/fwdpe/umetrack.
                continue;
            }
            error = "unsupported ncnn layer in CDSP HMX backbone: " + L.type;
            return false;
        }

        const std::string& final_blob = layers.back().outs[0];
        BlobInfo fb = blobs.at(final_blob);
        desc.out_c   = fb.c;
        desc.out_h   = fb.h;
        desc.out_w   = fb.w;
        desc.out_buf = fb.buf;

        // Clean weight cache lines & write descriptor
        dcache_clean_arm64(w_base, w_cur);
        uint8_t* desc_dst = dev.cached() + CDSP_DESC_OFF + model_slot * sizeof(CdspHmxModelDesc);
        std::memcpy(desc_dst, &desc, sizeof(desc));
        dcache_clean_arm64(desc_dst, sizeof(desc));

        uploaded_gen = dev.next_gen();
        built_h = in_h;
        built_w = in_w;
        out_c = static_cast<int>(fb.c);
        out_h = static_cast<int>(fb.h);
        out_w = static_cast<int>(fb.w);
        std::fprintf(stderr, "fht-trackerd: cdsp_hmx: uploaded %s -> slot %u (%u ops, %.2f MB FP16, %dx%d -> %dx%dx%d)\n",
                     param_path.c_str(), model_slot, desc.num_ops, w_cur / (1024.0 * 1024.0),
                     in_h, in_w, out_c, out_h, out_w);
        return true;
    }
};

CdspHmxBackbone::CdspHmxBackbone() : impl_(std::make_unique<Impl>()) {}
CdspHmxBackbone::~CdspHmxBackbone() = default;

bool CdspHmxBackbone::load(const std::string& files, std::string& error) {
    impl_->param_path = files + ".ncnn.param";
    impl_->bin_path   = files + ".ncnn.bin";
    if (!parse_ncnn_param(impl_->param_path, impl_->layers, error)) return false;
    std::ifstream bin_check(impl_->bin_path, std::ios::binary);
    if (!bin_check) {
        error = impl_->bin_path + " not found";
        return false;
    }
    if (!CdspHmxDevice::instance().ensure_connected(error)) return false;
    return true;
}

bool CdspHmxBackbone::run(const float* crops, int n, int h, int w, Tensor& features, std::string& error,
                          const bool* active) {
    if (n <= 0 || h <= 0 || w <= 0) {
        error = "cdsp_hmx: invalid input shape";
        return false;
    }
    const size_t px = static_cast<size_t>(h) * w;

    // Identify active vs inactive slots: when `active` is supplied (e.g. MetaDetector's 4-slot input),
    // skip inactive slots directly without scanning every pixel; otherwise fall back to all-zero detection.
    std::vector<int> todo;
    todo.reserve(static_cast<size_t>(n));
    std::vector<float> local_black;
    int black_oc = 0, black_oh = 0, black_ow = 0;
    int black_todo_idx = -1;
    {
        std::lock_guard<std::mutex> lk(impl_->black_m);
        const bool have_black = !impl_->black_feat.empty() && impl_->black_h == h && impl_->black_w == w;
        for (int k = 0; k < n; ++k) {
            bool inactive = false;
            if (active) {
                inactive = !active[k];
            } else {
                const float* c = crops + static_cast<size_t>(k) * px;
                inactive = std::all_of(c, c + px, [](float v) { return v == 0.0f; });
            }
            if (inactive) {
                if (have_black) {
                    if (local_black.empty()) {
                        local_black = impl_->black_feat;
                        black_oc = impl_->black_oc;
                        black_oh = impl_->black_oh;
                        black_ow = impl_->black_ow;
                    }
                    continue;
                }
                if (black_todo_idx < 0) {
                    black_todo_idx = static_cast<int>(todo.size());
                    todo.push_back(k);
                }
                continue;
            }
            todo.push_back(k);
        }
    }

    auto& dev = CdspHmxDevice::instance();
    std::vector<float> out_f32;
    int oc = 0, oh = 0, ow = 0;

    if (!todo.empty()) {
        std::lock_guard<std::mutex> lk(dev.mutex());
        if (impl_->built_h != h || impl_->built_w != w) {
            if (!impl_->build_and_upload_locked(h, w, error)) return false;
        }
        oc = impl_->out_c;
        oh = impl_->out_h;
        ow = impl_->out_w;
        const size_t m = todo.size();
        const size_t in_bytes  = m * px * sizeof(uint16_t);
        const size_t hw        = static_cast<size_t>(oh) * ow;
        const size_t hw_pad    = (hw + 1u) & ~size_t(1);
        const size_t out_nc    = (static_cast<size_t>(oc) + 31u) >> 5;
        const size_t out_per   = static_cast<size_t>(oc) * hw;
        const size_t raw_crop_u16 = out_nc * hw_pad * 32u;
        const size_t out_bytes_raw = m * raw_crop_u16 * sizeof(uint16_t);
        const size_t in_aligned = (in_bytes + 4095u) & ~size_t(4095);
        if (in_aligned + out_bytes_raw > CDSP_IO_SIZE) {
            error = "cdsp_hmx: I/O buffer overflow";
            return false;
        }

        uint16_t* in_ddr  = reinterpret_cast<uint16_t*>(dev.cached() + CDSP_IO_OFF);
        uint16_t* out_ddr = reinterpret_cast<uint16_t*>(dev.cached() + CDSP_IO_OFF + in_aligned);

        // ARM64 NEON hardware FP32 -> FP16 input conversion
        for (size_t j = 0; j < m; ++j) {
            const float* src = crops + static_cast<size_t>(todo[j]) * px;
            uint16_t* dst = in_ddr + j * px;
            size_t i = 0;
            for (; i + 7 < px; i += 8) {
                float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
                float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4));
                vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
            }
            for (; i < px; ++i) dst[i] = f32_to_f16(src[i]);
        }
        dcache_clean_arm64(in_ddr, in_bytes);

        CdspHmxCtrl req{}, resp{};
        req.cmd         = CDSP_HMX_CMD_RUN_MODEL;
        req.model_slot  = impl_->model_slot;
        req.n_crops     = static_cast<uint32_t>(m);
        req.in_ddr_va   = CDSP_DDR_BASE + CDSP_IO_OFF;
        req.out_ddr_va  = CDSP_DDR_BASE + CDSP_IO_OFF + static_cast<uint32_t>(in_aligned);
        req.reserved[0] = impl_->uploaded_gen;
        if (!dev.call_locked(req, resp, error)) return false;
        static const bool prof_en = (std::getenv("FHT_HMX_PROFILE") != nullptr);
        if (prof_en) {
            std::fprintf(stderr, "  [prof slot=%u n=%zu] cdsp=%u us (pf_wait=%u pack=%u hmx_store=%u op01=%u out_wr=%u)\n",
                         impl_->model_slot, m, resp.elapsed_us,
                         resp.reserved[0], resp.reserved[1], resp.reserved[2], resp.reserved[3], resp.reserved[4]);
        }

        dcache_inv_arm64(out_ddr, out_bytes_raw);
        // Fast NEON unpack of native HMX 2-pixel interleaved [m][Nc][hw_pad/2][64 u16] -> NCHW FP32
        // Reads each 128B vector sequentially in L1 cache and converts 4 channels x 2 pixels via vld2 + vcvt!
        out_f32.resize(m * out_per);
        for (size_t j = 0; j < m; ++j) {
            const uint16_t* crop_raw = out_ddr + j * raw_crop_u16;
            float* crop_dst = out_f32.data() + j * out_per;
            for (size_t cg = 0; cg < out_nc; ++cg) {
                const uint16_t* cg_base = crop_raw + cg * hw_pad * 32u;
                const size_t c_base = cg * 32u;
                const size_t c_lim = std::min<size_t>(32u, static_cast<size_t>(oc) - c_base);
                for (size_t p = 0; p < hw; p += 2) {
                    const uint16_t* vec = cg_base + (p >> 1) * 64u;
                    const bool has_odd = (p + 1 < hw);
                    size_t cl = 0;
                    for (; cl + 3 < c_lim; cl += 4) {
                        uint16x4x2_t eo = vld2_u16(vec + 2u * cl);
                        float32x4_t fe = vcvt_f32_f16(vreinterpret_f16_u16(eo.val[0]));
                        float32x4_t fo = vcvt_f32_f16(vreinterpret_f16_u16(eo.val[1]));
                        float* p0 = crop_dst + (c_base + cl + 0u) * hw + p;
                        float* p1 = crop_dst + (c_base + cl + 1u) * hw + p;
                        float* p2 = crop_dst + (c_base + cl + 2u) * hw + p;
                        float* p3 = crop_dst + (c_base + cl + 3u) * hw + p;
                        p0[0] = vgetq_lane_f32(fe, 0);
                        p1[0] = vgetq_lane_f32(fe, 1);
                        p2[0] = vgetq_lane_f32(fe, 2);
                        p3[0] = vgetq_lane_f32(fe, 3);
                        if (has_odd) {
                            p0[1] = vgetq_lane_f32(fo, 0);
                            p1[1] = vgetq_lane_f32(fo, 1);
                            p2[1] = vgetq_lane_f32(fo, 2);
                            p3[1] = vgetq_lane_f32(fo, 3);
                        }
                    }
                    for (; cl < c_lim; ++cl) {
                        float* plane = crop_dst + (c_base + cl) * hw;
                        plane[p] = f16_to_f32(vec[2u * cl]);
                        if (has_odd) plane[p + 1] = f16_to_f32(vec[2u * cl + 1u]);
                    }
                }
            }
        }
    } else {
        oc = black_oc;
        oh = black_oh;
        ow = black_ow;
    }

    const size_t out_per = static_cast<size_t>(oc) * oh * ow;
    if (black_todo_idx >= 0) {
        const size_t j = static_cast<size_t>(black_todo_idx);
        local_black.assign(out_f32.begin() + j * out_per, out_f32.begin() + (j + 1) * out_per);
        std::lock_guard<std::mutex> lk(impl_->black_m);
        impl_->black_feat = local_black;
        impl_->black_h = h;
        impl_->black_w = w;
        impl_->black_oc = oc;
        impl_->black_oh = oh;
        impl_->black_ow = ow;
    }

    features.shape = {n, oc, oh, ow};
    features.data.resize(static_cast<size_t>(n) * out_per);
    std::vector<int> slot_to_todo(static_cast<size_t>(n), -1);
    for (size_t j = 0; j < todo.size(); ++j) {
        slot_to_todo[static_cast<size_t>(todo[j])] = static_cast<int>(j);
    }

    for (int k = 0; k < n; ++k) {
        float* dst = features.data.data() + static_cast<size_t>(k) * out_per;
        const int idx = slot_to_todo[static_cast<size_t>(k)];
        if (idx >= 0) {
            std::memcpy(dst, out_f32.data() + static_cast<size_t>(idx) * out_per, out_per * sizeof(float));
        } else {
            std::memcpy(dst, local_black.data(), out_per * sizeof(float));
        }
    }
    return true;
}

#else

struct CdspHmxBackbone::Impl {};
CdspHmxBackbone::CdspHmxBackbone() = default;
CdspHmxBackbone::~CdspHmxBackbone() = default;
bool CdspHmxBackbone::load(const std::string&, std::string& error) {
    error = "cdsp_hmx is only available on Steam Frame (Linux aarch64)";
    return false;
}
bool CdspHmxBackbone::run(const float*, int, int, int, Tensor&, std::string& error, const bool*) {
    error = "cdsp_hmx not supported on this platform";
    return false;
}

#endif

}  // namespace fht
