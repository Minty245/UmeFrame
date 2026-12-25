#version 450
// hand_model = passthrough: the tracker's picture of your hand and what's near it (tools/hand_photo_view.h). A grid over
// the overlay, bent to the hand's depth, and where each of its points was on the pictures: near the hand they go along with
// the bones next to them, further out they stay where they were in the room.
layout(push_constant) uniform PC {
    mat4 vp;
    vec4 eye;
    vec4 color;
    vec4 params;
    vec4 edge;
} pc;

struct View {
    mat4 cam;   // camera from head
    vec4 f;     // fx, fy, cx, cy (pixels)
    vec4 k;     // Kannala-Brandt
    vec4 look;  // brightness, 1 = there's a picture
};
layout(set = 1, binding = 0) uniform Hand {
    mat4 mesh[52];   // the hand models' (mesh.vert); not used here
    View view[2];
    vec4 on[26];     // the joints seen from between your eyes: x y on the overlay (m), how far beyond it, radius there (m)
    vec4 now[26];    // the joints now
    vec4 then_[26];  // and in the pictures (head frame)
    mat4 turn;       // how directions turned from now to then
    mat4 room;       // the head frame of the pictures from the room now ([3][3] = 0: not known)
    vec4 mid;        // between your eyes
    vec4 c, x, y;    // the overlay: center (w = half its width) and axes
    vec4 circle;     // center on the overlay, radius (m), how much the area is that circle instead of the hand's shape (0-1)
    vec4 own, other; // the middle of this hand, and of the other (w = 1: it's shown too)
} h;

layout(location = 0) out float away;    // meters from the outline
layout(location = 1) out vec4 at;       // both pictures' pixels
layout(location = 2) out float theirs;  // meters nearer to the other hand than to this one

const int kCells = 80;  // as hand_photo_view.h
// Joint 0 is a point down the wrist (hand_photo_view.h).
const ivec2 kBones[25] = ivec2[25](
    ivec2(0, 1), ivec2(1, 2), ivec2(2, 3), ivec2(3, 4), ivec2(4, 5),
    ivec2(1, 6), ivec2(6, 7), ivec2(7, 8), ivec2(8, 9), ivec2(9, 10),
    ivec2(1, 11), ivec2(11, 12), ivec2(12, 13), ivec2(13, 14), ivec2(14, 15),
    ivec2(1, 16), ivec2(16, 17), ivec2(17, 18), ivec2(18, 19), ivec2(19, 20),
    ivec2(1, 21), ivec2(21, 22), ivec2(22, 23), ivec2(23, 24), ivec2(24, 25));

vec2 on_picture(View v, vec3 p) {
    vec3 q = (v.cam * vec4(p, 1.0)).xyz;
    float r = length(q.xy), th = atan(r, q.z), t2 = th * th;
    float d = th * (1.0 + t2 * (v.k.x + t2 * (v.k.y + t2 * (v.k.z + t2 * v.k.w))));
    return v.f.xy * q.xy * (r > 1e-9 ? d / r : 0.0) + v.f.zw;
}

void main() {
    vec2 g = vec2(gl_VertexIndex % (kCells + 1), gl_VertexIndex / (kCells + 1)) / float(kCells);
    vec2 p = (g * 2.0 - 1.0) * h.c.w;
    float hand = 1e9, sum = 0.0, scale = 0.0;
    vec3 joint = vec3(0.0), was = vec3(0.0);
    for (int i = 0; i < 25; ++i) {
        vec4 a = h.on[kBones[i].x], b = h.on[kBones[i].y];
        vec2 ab = b.xy - a.xy;
        float t = clamp(dot(p - a.xy, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
        float d = distance(p, a.xy + ab * t) - mix(a.w, b.w, t);
        hand = min(hand, d);
        float w = 1.0 / (max(d, 0.0) + 0.006);
        w *= w * w;
        sum += w;
        scale += w * mix(a.z, b.z, t);
        joint += w * mix(h.now[kBones[i].x].xyz, h.now[kBones[i].y].xyz, t);
        was += w * mix(h.then_[kBones[i].x].xyz, h.then_[kBones[i].y].xyz, t);
    }
    vec3 on = h.c.xyz + h.x.xyz * p.x + h.y.xyz * p.y;
    vec3 now = h.mid.xyz + (on - h.mid.xyz) * (scale / sum);
    vec3 then_ = was / sum + mat3(h.turn) * (now - joint / sum);
    then_ = mix(then_, (h.room * vec4(now, 1.0)).xyz, h.room[3][3] * smoothstep(0.01, 0.06, hand));
    at = vec4(on_picture(h.view[0], then_), on_picture(h.view[1], then_));
    away = mix(hand, distance(p, h.circle.xy) - h.circle.z, h.circle.w);
    theirs = h.other.w > 0.5 ? distance(now, h.own.xyz) - distance(now, h.other.xyz) : -1.0;
    gl_Position = pc.vp * vec4(now, 1.0);
}
