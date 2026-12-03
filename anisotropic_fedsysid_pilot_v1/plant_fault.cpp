#include "Exp1_MinModelTemp.h"
#include <algorithm>
#include <cmath>

// config: [mass, Jxx, Jyy, Izz, motorT, Ct, Cm, yaw_rate_gain]
// fault_type:
//   0 = normal (identical to v7/plant.cpp)
//   1 = single-motor LoE: motor 0 efficiency *= (1 - fault_mag)
//   2 = yaw-pair actuator LoE: motors 0 & 1 (CW pair, mix[:,2]=+1) efficiency *= (1 - fault_mag)
//   3 = yaw gyro bias fault: sensor gyro_z += fault_mag [rad/s] (enters controller + telemetry)
//   4 = roll gyro bias fault: sensor gyro_x += fault_mag [rad/s]
extern "C" __declspec(dllexport) void flight_fault(
        const double* config, const double* refs, int frames, int seed,
        int fault_type, int fault_frame, double fault_mag, double* recordings) {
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
    p.ModelInit_PosE[2] = -20;
    p.ModelInit_RPM = 480;
    plant.initialize();
    plant.step();
    double integral = 0;
    const int mix[4][3] = {{-1, 1, 1}, {1, -1, 1}, {1, 1, -1}, {-1, -1, -1}};
    for (int frame = 0; frame < frames; ++frame) {
        auto& out = plant.Exp1_MinModelTemp_Y;
        auto* state = out.VehileInfo60d;
        const double* ref = refs + 4 * frame;
        double* row = recordings + 15 * frame;
        for (int i = 0; i < 3; ++i) row[i] = out.HILSensor30d[4 + i];
        bool active = (fault_type != 0 && frame >= fault_frame);
        if (active && fault_type == 3) row[2] += fault_mag;
        if (active && fault_type == 4) row[0] += fault_mag;

        double u[4];
        double error = 20 + ref[3] + state[8];
        integral = std::clamp(integral + 0.02 * error, -2.0, 2.0);
        u[3] = std::clamp(0.55 + 0.075 * error + 0.10 * state[5] + 0.07 * integral, 0.28, 0.82);
        for (int i = 0; i < 3; ++i) {
            double desired = (i == 2) ? ref[i] : 3.0 * (ref[i] - state[9 + i]);
            u[i] = std::clamp((i == 2 ? config[7] : 0.055) * (desired - row[i]), -0.09, 0.09);
        }
        std::copy(u, u + 4, row + 3);
        for (int motor = 0; motor < 4; ++motor) {
            double input = u[3];
            for (int i = 0; i < 3; ++i) input += mix[motor][i] * u[i];
            if (active && fault_type == 1 && motor == 0) input *= (1.0 - fault_mag);
            if (active && fault_type == 2 && (motor == 0 || motor == 1)) input *= (1.0 - fault_mag);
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
