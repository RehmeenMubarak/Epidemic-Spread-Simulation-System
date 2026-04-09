#pragma once
#include "config.h"
#include <vector>

struct Person {
    float x, y;
    float vx, vy;
    State state;
    int   timer;
    bool  isolated;

    Person() : x(0), y(0), vx(0), vy(0),
               state(State::SUSCEPTIBLE), timer(0), isolated(false) {}
};

struct Stats {
    int susceptible = 0;
    int exposed     = 0;
    int infected    = 0;
    int recovered   = 0;
    int vaccinated  = 0;
    int total       = 0;
    double seq_time = 0.0;
    double omp_time = 0.0;
};

struct SimParams {
    int   population      = DEFAULT_POP;
    float infect_radius   = DEFAULT_INFECT_RAD;
    float infect_prob     = DEFAULT_INFECT_PROB;
    int   infect_duration = DEFAULT_INFECT_DUR;
    int   expose_duration = DEFAULT_EXPOSE_DUR;
    float speed           = DEFAULT_SPEED;
    float vaccinate_frac  = VACCINATE_FRAC;
    bool  social_distance = false;
    bool  use_openmp      = true;
    bool  use_opencl      = false;
    int   initial_infected= 5;
};
