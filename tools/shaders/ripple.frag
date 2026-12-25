#version 450
// keyboard_effect = ripple: the surface keyboard's picture with rings on it, as from drops in water (tools/keyboard_effects.h).
// Each drop has three, a soft light crest with a faint trough behind it.
layout(set = 0, binding = 0) uniform sampler2D tex;  // the keyboard, straight alpha

layout(push_constant) uniform PC {
    uvec2 ring[12];  // where (x, y from the picture's corner), then the outer ring's radius and its strength: 2 x 16 bits each
    vec4 color;      // of the crests; a = 1 on light keys
    vec4 map;        // the picture's mm per pixel, its size in mm (what the rings' numbers are parts of), how many rings
} pc;

layout(location = 0) out vec4 o;

void main() {
    vec4 key = texelFetch(tex, ivec2(gl_FragCoord.xy), 0);
    vec2 mm = gl_FragCoord.xy * pc.map.x;
    float a = 0.0;
    for (int i = 0; i < int(pc.map.w); ++i) {
        vec2 at = unpackUnorm2x16(pc.ring[i].x) * pc.map.yz, size = unpackUnorm2x16(pc.ring[i].y);
        float r = size.x * 100.0, d = distance(mm, at);
        if (d > r + 10.0) continue;
        for (int k = 0; k < 3; ++k) {
            float rr = r - float(k) * 9.5;
            if (rr < 1.0) break;
            float u = (d - rr) / (2.0 + r * 0.012), v = u + 1.7;
            a += size.y * (k == 0 ? 1.0 : k == 1 ? 0.55 : 0.28) * (0.42 * exp(-u * u) - 0.13 * exp(-v * v));
        }
    }
    bool light = pc.color.a > 0.5;
    a = clamp(a, -0.25, 0.55) * (light ? 0.8 : 1.0);
    // Only where the keyboard is. Crests go over it, so they show on see-through keys too.
    float up = max(a, 0.0) * min(key.a * 6.0, 1.0), alpha = up + key.a * (1.0 - up);
    vec3 c = alpha > 0.0 ? (pc.color.rgb * up + key.rgb * key.a * (1.0 - up)) / alpha : key.rgb;
    if (a < 0.0) c = light ? mix(c, vec3(1.0), -a) : c * (1.0 + a);
    o = vec4(c, alpha);
}
