#include "output/packet.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fht {
namespace {

wire::Pose to_wire(const Pose& p) {
    return {p.position.x, p.position.y, p.position.z, p.orientation.w, p.orientation.x, p.orientation.y,
            p.orientation.z};
}

void fill(wire::Hand& w, const HandFrame& f, uint8_t side) {
    std::memset(&w, 0, sizeof(w));
    w.side = side;
    w.tracked = f.hand.tracked ? 1 : 0;
    if (!w.tracked) return;
    w.buttons = f.buttons;
    w.gestures = f.gestures;
    w.confidence = f.hand.confidence;
    for (int i = 0; i < 4; ++i) w.pinch[i] = f.pinch[i];
    w.grip = f.grip;
    w.aim = to_wire(f.aim);
    for (int j = 0; j < kJointCount; ++j) {
        w.joints[j].pose = to_wire(f.hand.joints[j].pose);
        w.joints[j].radius = f.hand.joints[j].radius;
    }
}

}  // namespace

void quiet_hand(wire::Hand& hand) {
    hand.buttons = 0;
    hand.gestures = 0;
    std::memset(hand.pinch, 0, sizeof(hand.pinch));  // packed: no references into it
    hand.grip = 0;
    hand.aim.py -= 100;         // starts far below the floor: SteamVR has no laser to draw where you'd see it
    hand.aim.qw = 0.70710678f;  // -Z turned to -Y
    hand.aim.qx = -0.70710678f;
    hand.aim.qy = hand.aim.qz = 0;
}

wire::Packet make_packet(const HandFrame& left, const HandFrame& right, uint32_t sequence, int64_t timestamp_ns) {
    wire::Packet p;
    std::memset(&p, 0, sizeof(p));
    p.magic = wire::kMagic;
    p.version = wire::kCompactVersion;
    p.size = kWireBytes;
    p.sequence = sequence;
    p.timestamp_ns = timestamp_ns;
    fill(p.hands[0], left, 0);
    fill(p.hands[1], right, 1);
    return p;
}

namespace {

// Little-endian writer / reader (the Frame and PCs are all little-endian; memcpy keeps it alignment-safe).
struct Writer {
    uint8_t* p;
    template <class T> void put(T v) { std::memcpy(p, &v, sizeof(T)); p += sizeof(T); }
    void u8(float v01) { put<uint8_t>(static_cast<uint8_t>(std::lround(std::clamp(v01, 0.0f, 1.0f) * 255.0f))); }
    void i16(float v, float step) {
        put<int16_t>(static_cast<int16_t>(std::clamp(std::lround(v / step), -32767L, 32767L)));
    }
    void quat(const wire::Pose& q) {
        float n = std::sqrt(q.qw * q.qw + q.qx * q.qx + q.qy * q.qy + q.qz * q.qz);
        float k = n > 1e-6f ? 1.0f / n : 0.0f;
        for (float c : {q.qw, q.qx, q.qy, q.qz}) i16(c * k, 1.0f / 32767.0f);
    }
};
struct Reader {
    const uint8_t* p;
    template <class T> T get() { T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    float u8() { return get<uint8_t>() / 255.0f; }
    float i16(float step) { return get<int16_t>() * step; }
    void quat(wire::Pose& q) {
        q.qw = i16(1.0f / 32767.0f); q.qx = i16(1.0f / 32767.0f); q.qy = i16(1.0f / 32767.0f); q.qz = i16(1.0f / 32767.0f);
        float n = std::sqrt(q.qw * q.qw + q.qx * q.qx + q.qy * q.qy + q.qz * q.qz);
        if (n > 1e-6f) { q.qw /= n; q.qx /= n; q.qy /= n; q.qz /= n; } else q = {q.px, q.py, q.pz, 1, 0, 0, 0};
    }
};
constexpr float kPosStep = 0.00002f;     // 0.02 mm: joint offsets from the palm
constexpr float kRadiusStep = 0.00001f;  // 0.01 mm
constexpr float kJointRateStep = 0.001f;  // rad/s
constexpr float kMaxJointRate = 32767 * kJointRateStep;
constexpr int kHeaderBytes = 24;
constexpr int kHandBytes = 5 + 6 + 12 + 20 + wire::kHandJoints * 16 - 6;  // the palm's own offset isn't sent
constexpr int kUpsamplerHandBytes = 12 + 8 + 12 + 12 + wire::kHandJoints * (6 + 1);
constexpr uint8_t kUpsamplerFlags = wire::kUpsampled | wire::kUpsamplerRestart | wire::kUpsamplerPresetMask;

bool has_upsampler_sample(uint32_t packet_flags, const wire::Hand& hand) {
    return (packet_flags & wire::kRoomSpace) && hand.tracked && (hand.flags & wire::kUpsampled);
}

void write_upsampler_hand(Writer& w, const wire::UpsamplerHand& h) {
    w.put(h.root.px);
    w.put(h.root.py);
    w.put(h.root.pz);
    w.quat(h.root);
    for (float v : h.velocity) w.put(v);
    for (float v : h.angular_velocity) w.put(v);
    for (const auto& rate : h.joint_rates) {
        for (float v : rate) {
            const float capped = std::isnan(v) ? 0.0f : std::clamp(v, -kMaxJointRate, kMaxJointRate);
            w.i16(capped, kJointRateStep);
        }
    }
    for (uint8_t cap : h.time_to_limit_ms) w.put(cap);
}

void read_upsampler_hand(Reader& r, wire::UpsamplerHand& h) {
    h.root.px = r.get<float>();
    h.root.py = r.get<float>();
    h.root.pz = r.get<float>();
    r.quat(h.root);
    for (float& v : h.velocity) v = r.get<float>();
    for (float& v : h.angular_velocity) v = r.get<float>();
    for (auto& rate : h.joint_rates)
        for (float& v : rate) v = r.i16(kJointRateStep);
    for (uint8_t& cap : h.time_to_limit_ms) cap = r.get<uint8_t>();
}

}  // namespace

int encode_packet(const wire::Packet& p, uint8_t* out, const wire::UpsamplerPacket& upsampler) {
    Writer w{out};
    w.put<uint32_t>(wire::kMagic);
    w.put<uint16_t>(wire::kCompactVersion);
    w.put<uint16_t>(static_cast<uint16_t>(kWireBytes));
    w.put<uint32_t>(p.sequence);
    w.put<uint32_t>(p.flags);
    w.put<int64_t>(p.timestamp_ns);
    for (const wire::Hand& h : p.hands) {
        w.put<uint8_t>(h.tracked);
        w.put<uint8_t>(h.side);
        w.put<uint8_t>(h.buttons);
        w.put<uint8_t>(has_upsampler_sample(p.flags, h) ? h.flags : h.flags & ~kUpsamplerFlags);
        w.put<uint8_t>(h.gestures);
        w.u8(h.confidence);
        for (float v : h.pinch) w.u8(v);
        w.u8(h.grip);
        const wire::Pose& palm = h.joints[0].pose;
        w.put<float>(palm.px); w.put<float>(palm.py); w.put<float>(palm.pz);
        w.put<float>(h.aim.px); w.put<float>(h.aim.py); w.put<float>(h.aim.pz);
        w.quat(h.aim);
        for (int j = 0; j < wire::kHandJoints; ++j) {
            const wire::Joint& jt = h.joints[j];
            if (j > 0) {
                w.i16(jt.pose.px - palm.px, kPosStep);
                w.i16(jt.pose.py - palm.py, kPosStep);
                w.i16(jt.pose.pz - palm.pz, kPosStep);
            }
            w.quat(jt.pose);
            w.put<uint16_t>(static_cast<uint16_t>(std::clamp(std::lround(jt.radius / kRadiusStep), 0L, 65535L)));
        }
    }
    // Reserved v5 finger confidence bytes. This tracker supplies no per-finger scores.
    for (int i = 0; i < 10; ++i) w.put<uint8_t>(255);
    w.put(upsampler.send_ns);
    for (size_t side = 0; side < upsampler.hands.size(); ++side) {
        if (has_upsampler_sample(p.flags, p.hands[side])) {
            write_upsampler_hand(w, upsampler.hands[side]);
        } else {
            std::memset(w.p, 0, kUpsamplerHandBytes);
            w.p += kUpsamplerHandBytes;
        }
    }
    return static_cast<int>(w.p - out);
}

bool incompatible_packet(const void* data, int size) {
    if (size < kHeaderBytes) return false;
    Reader r{static_cast<const uint8_t*>(data)};
    return r.get<uint32_t>() == wire::kMagic && r.get<uint16_t>() != wire::kCompactVersion &&
           r.get<uint16_t>() == size;
}

bool read_packet(const void* data, int size, wire::Packet& out, wire::UpsamplerPacket* upsampler) {
    if (upsampler) *upsampler = {};
    if (size != kWireBytes) return false;
    Reader r{static_cast<const uint8_t*>(data)};
    std::memset(&out, 0, sizeof(out));
    out.magic = r.get<uint32_t>();
    out.version = r.get<uint16_t>();
    uint16_t bytes = r.get<uint16_t>();
    if (out.magic != wire::kMagic || out.version != wire::kCompactVersion || bytes != size) return false;
    out.size = bytes;
    out.sequence = r.get<uint32_t>();
    out.flags = r.get<uint32_t>();
    out.timestamp_ns = r.get<int64_t>();
    for (wire::Hand& h : out.hands) {
        h.tracked = r.get<uint8_t>();
        h.side = r.get<uint8_t>();
        h.buttons = r.get<uint8_t>();
        h.flags = r.get<uint8_t>();
        if (!has_upsampler_sample(out.flags, h)) h.flags &= ~kUpsamplerFlags;
        h.gestures = r.get<uint8_t>();
        h.confidence = r.u8();
        for (float& v : h.pinch) v = r.u8();
        h.grip = r.u8();
        float px = r.get<float>(), py = r.get<float>(), pz = r.get<float>();
        h.aim.px = r.get<float>(); h.aim.py = r.get<float>(); h.aim.pz = r.get<float>();
        r.quat(h.aim);
        for (int j = 0; j < wire::kHandJoints; ++j) {
            wire::Joint& jt = h.joints[j];
            if (j > 0) {
                jt.pose.px = px + r.i16(kPosStep);
                jt.pose.py = py + r.i16(kPosStep);
                jt.pose.pz = pz + r.i16(kPosStep);
            } else {
                jt.pose.px = px; jt.pose.py = py; jt.pose.pz = pz;
            }
            r.quat(jt.pose);
            jt.radius = r.get<uint16_t>() * kRadiusStep;
        }
    }
    if (upsampler) {
        r.p += 10;
        upsampler->send_ns = r.get<int64_t>();
        for (size_t side = 0; side < upsampler->hands.size(); ++side) {
            if (out.hands[side].flags & wire::kUpsampled) {
                read_upsampler_hand(r, upsampler->hands[side]);
            } else {
                r.p += kUpsamplerHandBytes;
            }
        }
    }
    return true;
}

static_assert(kHeaderBytes + 2 * kHandBytes + 10 + 8 + 2 * kUpsamplerHandBytes == kWireBytes);
static_assert(kWireBytes <= 1452, "compact frame must fit a 1500-byte path without fragmentation");

Pose to_pose(const wire::Pose& p) { return {{p.px, p.py, p.pz}, {p.qw, p.qx, p.qy, p.qz}}; }

HandState to_hand_state(const wire::Hand& w) {
    HandState h;
    h.side = w.side ? Side::Right : Side::Left;
    h.tracked = w.tracked != 0;
    h.confidence = w.confidence;
    for (int j = 0; j < kJointCount; ++j) {
        h.joints[j].pose = to_pose(w.joints[j].pose);
        h.joints[j].radius = w.joints[j].radius;
    }
    return h;
}

}  // namespace fht
