#pragma once

constexpr int   WIN_W             = 1280;
constexpr int   WIN_H             = 800;
constexpr int   SIM_W             = 900;
constexpr int   UI_W              = 380;
constexpr int   DEFAULT_POP       = 2000;
constexpr float DEFAULT_INFECT_RAD= 12.0f;
constexpr float DEFAULT_INFECT_PROB= 0.3f;
constexpr int   DEFAULT_INFECT_DUR= 300;
constexpr int   DEFAULT_EXPOSE_DUR= 100;
constexpr float DEFAULT_SPEED     = 1.5f;
constexpr float VACCINATE_FRAC    = 0.0f;

enum class State { SUSCEPTIBLE, EXPOSED, INFECTED, RECOVERED, VACCINATED };
