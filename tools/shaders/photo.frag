#version 450
// hand_model = passthrough (photo.vert): the first camera's picture, the second's where that one ends, fading out at the
// area's edge.
layout(location = 0) in float away;
layout(location = 1) in vec4 at;
layout(location = 2) in float theirs;
layout(set = 0, binding = 0) uniform sampler2D tex;  // both pictures side by side

layout(push_constant) uniform PC {
    mat4 vp;
    vec4 eye;
    vec4 color;   // tint
    vec4 params;  // x = how far the area goes past the hand (m), y = how much of that fades out (m)
    vec4 edge;
} pc;

struct View {
    mat4 cam;
    vec4 f;
    vec4 k;
    vec4 look;
};
layout(set = 1, binding = 0) uniform Hand {
    mat4 mesh[52];
    View view[2];
    vec4 joints[78];
    mat4 turn, room;
    vec4 mid;
    vec4 c, x, y;
    vec4 circle;
} h;

layout(location = 0) out vec4 o;

const float kSize = 512.0;  // as hand_photo.h

// Brightness, and whether the picture has this spot (less and less towards its edge).
vec2 look(int i, vec2 px) {
    vec2 in_ = min(px, vec2(kSize - 1.0) - px);
    vec2 q = clamp(px, vec2(0.5), vec2(kSize - 1.5));
    float l = textureLod(tex, vec2((q.x + 0.5 + kSize * float(i)) / (kSize * 2.0), (q.y + 0.5) / kSize), 0.0).r;
    return vec2(l * h.view[i].look.x, h.view[i].look.y * smoothstep(1.0, 20.0, min(in_.x, in_.y)));
}

void main() {
    float a = 1.0 - smoothstep(pc.params.x - pc.params.y, pc.params.x, away);
    // Two circles over each other: each shows its own hand's side, a little past the middle.
    a *= 1.0 - h.circle.w * smoothstep(0.02, 0.06, theirs);
    if (a <= 0.0) discard;
    vec2 one = look(0, at.xy), two = look(1, at.zw);
    float rest = (1.0 - one.y) * two.y;
    float have = one.y + rest;
    float l = (one.x * one.y + two.x * rest) / max(have, 1e-3);
    l = l / (1.0 + max(l - 0.75, 0.0));  // bright spots roll off instead of clipping
    a *= have;
    o = vec4(clamp(pc.color.rgb * l, 0.0, 1.0) * a, a);
}
