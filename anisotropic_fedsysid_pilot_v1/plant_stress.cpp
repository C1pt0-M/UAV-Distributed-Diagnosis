#include "Exp1_MinModelTemp.h"
#include <algorithm>
#include <cmath>
#include <random>

// config[10]: [mass, Jxx, Jyy, Izz, motorT, Ct, Cm, yaw_gain, rp_gain, arm_R_scale]
// stress[5]:  [colored_rho, colored_std, wind_mean, wind_turb_std, perm_yaw_scale]
//   - colored_rho in [0, 0.99), colored_std >= 0: closed-loop AR(1) colored gyro noise
//   - wind_mean, wind_turb_std >= 0: time-varying OU wind velocity [m/s]
//   - perm_yaw_scale: if != 0, multiplies yaw_cmd mix channel (e.g. 1.0 normal, -1.0 reversed, 0.25 degraded)
// fault_type:
//   0 = normal
//   1 = single-motor LoE (motor 0 efficiency *= 1 - fault_mag)
//   2 = yaw-pair LoE (motors 0 & 1 efficiency *= 1 - fault_mag)
//   3 = yaw gyro bias (+fault_mag rad/s)
//   4 = roll gyro bias (+fault_mag rad/s)
//   5 = pitch-pair LoE (motors 0 & 2 efficiency *= 1 - fault_mag)
extern "C" __declspec(dllexport) void flight_stress(
        const double* config, const double* stress, const double* refs,
        int frames, int seed,
        int fault_type, int fault_frame, double fault_mag,
        double* recordings) {
    MulticopterModelClass plant;
    auto& p = plant.Exp1_MinModelTemp_P;
    p.ModelParam_uavMass = config[0];
    for (int i = 0; i < 3; ++i) {
        p.ModelParam_uavJ[4 * i] = config[1 + i];
        p.UniformRandomNumber2_Seed[i] += seed;
        p.UniformRandomNumber1_Seed[i] += seed;
    }
    p.ModelParam_motorT = config[4];
    p.ModelParam_rotorCt = config[5];
    p.ModelParam_rotorCm = config[6];
    double yaw_gain = config[7];
    double rp_gain = (config[8] > 0.0) ? config[8] : 0.055;
    if (config[9] > 0.0) {
        p.ModelParam_uavR *= config[9];
    }
    p.ModelInit_PosE[2] = -20;
    p.ModelInit_RPM = 480;

    double rho = std::clamp(stress[0], 0.0, 0.995);
    double cstd = std::max(0.0, stress[1]);
    double wmean = stress[2];
    double wturb = std::max(0.0, stress[3]);
    double yaw_mix_scale = (stress[4] != 0.0) ? stress[4] : 1.0;

    std::mt19937_64 rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);
    std::normal_distribution<double> n01(0.0, 1.0);

    double cnoise[3] = {0.0, 0.0, 0.0};
    double c_innov = cstd * std::sqrt(std::max(0.0, 1.0 - rho * rho));
    if (cstd > 0.0) {
        for (int i = 0; i < 3; ++i) cnoise[i] = cstd * n01(rng);
    }

    double wind[3] = {wmean, 0.5 * wmean, 0.0};
    double w_rho = 0.96;  // ~0.5s gust correlation time at 50 Hz
    double w_innov = wturb * std::sqrt(1.0 - w_rho * w_rho);
    for (int i = 0; i < 3; ++i) p.WindDist_Value[i] = wind[i];

    plant.initialize();
    plant.step();
    double integral = 0.0;
    // hover throttle feed-forward adapted gently to mass/Ct so heavy/light drones stay airborne
    double hover_u3 = std::clamp(0.55 * std::sqrt((config[0] / 1.515) * (1.681e-5 / config[5])), 0.35, 0.72);
    const int mix[4][3] = {{-1, 1, 1}, {1, -1, 1}, {1, 1, -1}, {-1, -1, -1}};
    for (int frame = 0; frame < frames; ++frame) {
        if (wturb > 0.0 || wmean != 0.0) {
            wind[0] = wmean + w_rho * (wind[0] - wmean) + w_innov * n01(rng);
            wind[1] = 0.5 * wmean + w_rho * (wind[1] - 0.5 * wmean) + w_innov * n01(rng);
            wind[2] = w_rho * wind[2] + 0.35 * w_innov * n01(rng);
            for (int i = 0; i < 3; ++i) p.WindDist_Value[i] = wind[i];
        }

        auto& out = plant.Exp1_MinModelTemp_Y;
        auto* state = out.VehileInfo60d;
        const double* ref = refs + 4 * frame;
        double* row = recordings + 15 * frame;

        if (cstd > 0.0) {
            for (int i = 0; i < 3; ++i) {
                cnoise[i] = rho * cnoise[i] + c_innov * n01(rng);
            }
        }
        for (int i = 0; i < 3; ++i) {
            row[i] = out.HILSensor30d[4 + i] + cnoise[i];
        }
        bool active = (fault_type != 0 && frame >= fault_frame);
        if (active && fault_type == 3) row[2] += fault_mag;
        if (active && fault_type == 4) row[0] += fault_mag;

        double u[4];
        double error = 20.0 + ref[3] + state[8];
        integral = std::clamp(integral + 0.02 * error, -2.0, 2.0);
        u[3] = std::clamp(hover_u3 + 0.075 * error + 0.10 * state[5] + 0.07 * integral, 0.25, 0.85);
        for (int i = 0; i < 3; ++i) {
            double desired = (i == 2) ? ref[i] : 3.0 * (ref[i] - state[9 + i]);
            double gain = (i == 2) ? yaw_gain : rp_gain;
            u[i] = std::clamp(gain * (desired - row[i]), -0.14, 0.14);
        }
        std::copy(u, u + 4, row + 3);
        for (int motor = 0; motor < 4; ++motor) {
            double input = u[3];
            input += mix[motor][0] * u[0];
            input += mix[motor][1] * u[1];
            input += mix[motor][2] * yaw_mix_scale * u[2];
            if (active && fault_type == 1 && motor == 0) input *= (1.0 - fault_mag);
            if (active && fault_type == 2 && (motor == 0 || motor == 1)) input *= (1.0 - fault_mag);
            if (active && fault_type == 5 && (motor == 0 || motor == 2)) input *= (1.0 - fault_mag);
            plant.Exp1_MinModelTemp_U.inPWMs[motor] = std::clamp(input, 0.05, 0.95);
        }
        row[7] = state[2];
        row[8] = -state[8];
        std::copy(state + 27, state + 30, row + 9);
        std::copy(state + 9, state + 12, row + 12);
        for (int step = 0; step < 20; ++step) plant.step();
    }
    plant.terminate();
}
