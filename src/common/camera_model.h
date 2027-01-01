// Kannala-Brandt fisheye model with 4 coefficients ("kb" / "KB4" in Valve's calibration, the same model as OpenCV's
// fisheye and Monado's t_camera_models "fisheye"). Camera frame: x right, y down, z forward (OpenCV).
// Pixel convention: integer coordinates are pixel centers (Valve's file says "pixel_coordinates_convention": "integer").
//
// PSVR2's factory calibration (PSVR2 Toolkit shared memory) uses a 20-coefficient rational/tangential lens model with
// a small rotation instead; setting `psvr2` makes project()/unproject() use that model exactly.
#pragma once
#include <cmath>

#include "fht/math.h"

namespace fht {

struct KB4 {
    double fx = 0, fy = 0, cx = 0, cy = 0;
    double k[4] = {0, 0, 0, 0};
    bool psvr2 = false;  // use the PSVR2 20-coefficient model below instead of k[]
    double p[20] = {};

    bool valid() const { return fx > 0 && fy > 0; }

    // PSVR2 model (same math as the PSVR2 Toolkit's applyDistortionTransform): ideal normalized (x, y) -> distorted
    // normalized (x', y').
    void psvr2_distort(double x, double y, double out[2]) const {
        const double* c = p;
        double x2 = x * x, y2 = y * y, r2 = x2 + y2, xy2 = 2 * x * y;
        double r4 = r2 * r2, r8 = r4 * r4, r10 = r8 * r2, r12 = r8 * r4;
        double num = ((c[4] * r2 + c[1]) * r2 + c[0]) * r2 + c[16] * r12 + c[15] * r10 + c[14] * r8 + 1.0;
        double den = ((c[7] * r2 + c[6]) * r2 + c[5]) * r2 + c[19] * r12 + c[18] * r10 + c[17] * r8 + 1.0;
        double f = std::fabs(den) > 1e-12 ? num / den : 1.0;
        double xd = (c[9] * r2 + c[8]) * r2 + (2 * x2 + r2) * c[3] + xy2 * c[2] + f * x;
        double yd = (c[11] * r2 + c[10]) * r2 + (2 * y2 + r2) * c[2] + xy2 * c[3] + f * y;
        double cxr = std::cos(c[12]), sxr = std::sin(c[12]), cyr = std::cos(c[13]), syr = std::sin(c[13]);
        // R = R_y(p[13]) * R_x(p[12]) applied to (xd, yd, 1)
        double X = cyr * xd + syr * sxr * yd + syr * cxr;
        double Y = cxr * yd - sxr;
        double Z = -syr * xd + cyr * sxr * yd + cyr * cxr;
        if (std::fabs(Z) < 1e-12) {
            out[0] = out[1] = 1e9;
            return;
        }
        out[0] = X / Z;
        out[1] = Y / Z;
    }

    // theta (angle off the optical axis) -> distorted radius in normalized units.
    double distort(double th) const {
        if (psvr2) {
            double d[2];
            psvr2_distort(std::tan(th), 0.0, d);
            return std::sqrt(d[0] * d[0] + d[1] * d[1]);
        }
        double t2 = th * th;
        return th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
    }

    // 3D point in the camera frame -> pixel. Returns false for points with no valid projection.
    bool project(Vec3 p, double& u, double& v) const {
        if (psvr2) {
            if (!(p.z > 1e-6f)) return false;
            double d[2];
            psvr2_distort(static_cast<double>(p.x) / p.z, static_cast<double>(p.y) / p.z, d);
            u = fx * d[0] + cx;
            v = fy * d[1] + cy;
            return true;
        }
        double x = p.x, y = p.y, z = p.z;
        double r = std::sqrt(x * x + y * y);
        // Forward-facing crop rays need no quadrant correction. Keep the general calculation for the fisheye rim.
        double th = z > 0 ? std::atan(r / z) : std::atan2(r, z);
        if (th > 1.75) return false;  // > ~100 degrees off axis: beyond any lens here
        double d = distort(th);
        double s = r > 1e-12 ? d / r : 1.0 / (z > 0 ? z : 1e-12);
        u = fx * x * s + cx;
        v = fy * y * s + cy;
        return true;
    }

    // Pixel -> unit ray in the camera frame (Newton on theta).
    Vec3 unproject(double u, double v) const {
        double mx = (u - cx) / fx, my = (v - cy) / fy;
        if (psvr2) {
            double x = mx, y = my;
            for (int i = 0; i < 16; ++i) {
                double f[2];
                psvr2_distort(x, y, f);
                double ex = f[0] - mx, ey = f[1] - my;
                if (std::fabs(ex) + std::fabs(ey) < 1e-11) break;
                const double h = 1e-6;
                double fx1[2], fy1[2];
                psvr2_distort(x + h, y, fx1);
                psvr2_distort(x, y + h, fy1);
                double j00 = (fx1[0] - f[0]) / h, j10 = (fx1[1] - f[1]) / h;
                double j01 = (fy1[0] - f[0]) / h, j11 = (fy1[1] - f[1]) / h;
                double det = j00 * j11 - j01 * j10;
                if (std::fabs(det) < 1e-14) break;
                double dx = (j11 * ex - j01 * ey) / det;
                double dy = (-j10 * ex + j00 * ey) / det;
                x -= dx;
                y -= dy;
                if (std::fabs(dx) + std::fabs(dy) < 1e-11) break;
            }
            double n = 1.0 / std::sqrt(x * x + y * y + 1.0);
            return {static_cast<float>(x * n), static_cast<float>(y * n), static_cast<float>(n)};
        }
        double rd = std::sqrt(mx * mx + my * my);
        if (rd < 1e-12) return {0, 0, 1};
        double th = rd;
        for (int i = 0; i < 12; ++i) {
            double t2 = th * th;
            double f = distort(th) - rd;
            double df = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
            if (std::fabs(df) < 1e-12) break;
            double step = f / df;
            th -= step;
            if (std::fabs(step) < 1e-12) break;
        }
        double s = std::sin(th) / rd;
        return {static_cast<float>(mx * s), static_cast<float>(my * s), static_cast<float>(std::cos(th))};
    }
};

}  // namespace fht
