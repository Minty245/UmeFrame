#!/bin/sh
# Rebuild tools/handview_shaders.h from these shaders (needs glslangValidator).
set -e
cd "$(dirname "$0")"
t=$(mktemp -d)
for s in capsule.vert:kCapsuleVert capsule.frag:kCapsuleFrag mesh.vert:kMeshVert mesh.frag:kMeshFrag \
         photo.vert:kPhotoVert photo.frag:kPhotoFrag \
         ripple.vert:kRippleVert ripple.frag:kRippleFrag; do
    glslangValidator -V --vn "${s#*:}" -o "$t/${s%%:*}.h" "${s%%:*}" >/dev/null
done
{
    echo "// Generated from tools/shaders/{capsule,mesh,photo,ripple}.{vert,frag} with glslangValidator -V --vn <name> (see tools/shaders/build.sh)"
    echo "#pragma once"
    echo "#include <cstdint>"
    cat "$t/capsule.vert.h" "$t/capsule.frag.h" "$t/mesh.vert.h" "$t/mesh.frag.h" "$t/photo.vert.h" "$t/photo.frag.h" \
        "$t/ripple.vert.h" "$t/ripple.frag.h" | grep -v "pragma once" | grep -v "^	// [0-9]"
} > ../handview_shaders.h
rm -rf "$t"
