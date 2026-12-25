// What the cameras saw of a hand on one frame, kept in the surface keyboard's and touchpad's recordings so a stretch
// where typing goes wrong can be traced to the view (which cameras, how the crop was aimed, how bright it was).
#pragma once

struct HandViews {
    float views = 0;  // crops the pose network ran on (0-2)
    float fresh = 0;  // 1: the network ran on this frame (the image features are new), 0: they're from an earlier one
    float sigma = 0;  // the pose network's mean landmark uncertainty (m)
    struct View {
        float camera = -1;              // source camera index, -1: none
        float focal = 0;                // crop focal length (pixels of the 96 x 96 crop; larger = tighter crop)
        float axis[3] = {0, 0, 0};      // the crop's viewing direction in the head frame
        float mean = 0;                 // mean crop pixel value
    } view[2];
};
static_assert(sizeof(HandViews) == 15 * sizeof(float), "recorded as 15 floats");
