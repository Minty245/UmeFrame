#pragma once

#include <array>
#include <cmath>

namespace fht {

// Horn's absolute orientation: the largest eigenvector is the optimal (w, x, y, z) rotation.
inline std::array<double, 4> rigid_rotation(const double (&s)[3][3]) {
    const auto& [x, y, z] = s;
    double a[4][4] = {{x[0] + y[1] + z[2], y[2] - z[1], z[0] - x[2], x[1] - y[0]},
                      {y[2] - z[1], x[0] - y[1] - z[2], x[1] + y[0], z[0] + x[2]},
                      {z[0] - x[2], x[1] + y[0], -x[0] + y[1] - z[2], y[2] + z[1]},
                      {x[1] - y[0], z[0] + x[2], y[2] + z[1], -x[0] - y[1] + z[2]}};
    double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    double scale = 0;
    for (const auto& row : a)
        for (double e : row) scale += std::fabs(e);

    // Jacobi rotations avoid depending on the identity quaternion having a component along the answer.
    // In particular, an exact half-turn has a zero scalar component.
    for (int step = 0; step < 32; ++step) {
        int p = 0, q = 1;
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                if (std::fabs(a[i][j]) > std::fabs(a[p][q])) { p = i; q = j; }
        const double off = a[p][q];
        if (!(std::fabs(off) > scale * 1e-13)) break;
        const double tau = (a[q][q] - a[p][p]) / (2 * off);
        const double t = std::copysign(1.0 / (std::fabs(tau) + std::hypot(1.0, tau)), tau);
        const double c = 1.0 / std::sqrt(1 + t * t), sn = t * c;
        a[p][p] -= t * off;
        a[q][q] += t * off;
        a[p][q] = a[q][p] = 0;
        for (int i = 0; i < 4; ++i) {
            if (i != p && i != q) {
                const double ap = a[i][p], aq = a[i][q];
                a[i][p] = a[p][i] = c * ap - sn * aq;
                a[i][q] = a[q][i] = sn * ap + c * aq;
            }
            const double vp = v[i][p], vq = v[i][q];
            v[i][p] = c * vp - sn * vq;
            v[i][q] = sn * vp + c * vq;
        }
    }
    int largest = 0;
    for (int i = 1; i < 4; ++i)
        if (a[i][i] > a[largest][largest]) largest = i;
    return {v[0][largest], v[1][largest], v[2][largest], v[3][largest]};
}

}  // namespace fht
