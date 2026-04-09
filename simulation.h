#pragma once
#include "person.h"
#include "opencl_manager.h"
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <omp.h>

class Simulation {
public:
    std::vector<Person> people;
    SimParams           params;
    OpenCLManager       gpu;
    Stats               stats;

    std::vector<int> hist_S, hist_E, hist_I, hist_R;

    bool paused    = false;
    int  frame     = 0;

    std::mt19937 rng{42};

    // ── Initialise / reset ────────────────────────────────────────
    void init(const SimParams& p) {
        params = p;
        people.clear();
        hist_S.clear(); hist_E.clear();
        hist_I.clear(); hist_R.clear();
        frame = 0;

        std::uniform_real_distribution<float> rx(5.0f, (float)SIM_W - 5.0f);
        std::uniform_real_distribution<float> ry(5.0f, (float)WIN_H - 5.0f);
        std::uniform_real_distribution<float> rv(-p.speed, p.speed);

        people.resize(p.population);
        for (auto& per : people) {
            per.x  = rx(rng); per.y  = ry(rng);
            per.vx = rv(rng); per.vy = rv(rng);
            per.state = State::SUSCEPTIBLE;
            per.timer = 0;
        }

        // Pre-vaccinate a fraction
        int vcount = (int)(p.population * p.vaccinate_frac);
        for (int i = 0; i < vcount; i++)
            people[i].state = State::VACCINATED;

        // Seed initial infections
        int start = vcount;
        for (int i = 0; i < p.initial_infected && start + i < p.population; i++) {
            people[start + i].state = State::INFECTED;
            people[start + i].timer = p.infect_duration;
        }

        compute_stats();
    }

    // ── One simulation step ───────────────────────────────────────
    void step() {
        if (paused) return;
        frame++;

        if (params.use_openmp)
            _step_parallel();
        else
            _step_sequential();

        // Save timing BEFORE compute_stats resets stats struct
        double saved_omp = stats.omp_time;
        double saved_seq = stats.seq_time;

        compute_stats();

        // Restore timing values after reset
        stats.omp_time = saved_omp;
        stats.seq_time = saved_seq;

        hist_S.push_back(stats.susceptible);
        hist_E.push_back(stats.exposed);
        hist_I.push_back(stats.infected);
        hist_R.push_back(stats.recovered);

        // Keep last 600 frames of history
        if ((int)hist_S.size() > 600) {
            hist_S.erase(hist_S.begin());
            hist_E.erase(hist_E.begin());
            hist_I.erase(hist_I.begin());
            hist_R.erase(hist_R.begin());
        }
    }

    void compute_stats() {
        stats = Stats{};
        stats.total = (int)people.size();
        for (auto& p : people) {
            switch (p.state) {
                case State::SUSCEPTIBLE: stats.susceptible++; break;
                case State::EXPOSED:     stats.exposed++;     break;
                case State::INFECTED:    stats.infected++;    break;
                case State::RECOVERED:   stats.recovered++;   break;
                case State::VACCINATED:  stats.vaccinated++;  break;
            }
        }
    }

    // ── Infection density heatmap ─────────────────────────────────
    std::vector<float> get_heatmap(int gw, int gh) {
        std::vector<float> grid(gw * gh, 0.0f);
        for (auto& p : people) {
            if (p.state != State::INFECTED && p.state != State::EXPOSED) continue;
            int gx = std::min((int)(p.x / SIM_W * gw), gw - 1);
            int gy = std::min((int)(p.y / WIN_H * gh), gh - 1);
            grid[gy * gw + gx] += 1.0f;
        }
        float mx = *std::max_element(grid.begin(), grid.end());
        if (mx > 0.0f)
            for (auto& v : grid) v /= mx;
        return grid;
    }

private:
    // ══════════════════════════════════════════════════════════════
    //  SEQUENTIAL path
    // ══════════════════════════════════════════════════════════════
    void _step_sequential() {
        auto t0 = std::chrono::high_resolution_clock::now();
        _move_seq();
        _infect_seq();
        _tick_timers_seq();
        auto t1 = std::chrono::high_resolution_clock::now();
        stats.seq_time =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats.omp_time = stats.seq_time;
    }

    void _move_seq() {
        std::uniform_real_distribution<float> rnd(-0.3f, 0.3f);
        for (auto& p : people) {
            if (p.isolated) continue;
            p.vx += rnd(rng); p.vy += rnd(rng);
            _clamp_speed(p);
            _bounce(p);
        }
    }

    void _infect_seq() {
        int n  = (int)people.size();
        float r2 = params.infect_radius * params.infect_radius;
        std::uniform_real_distribution<float> rnd(0.0f, 1.0f);

        for (int i = 0; i < n; i++) {
            if (people[i].state != State::SUSCEPTIBLE) continue;
            for (int j = 0; j < n; j++) {
                if (people[j].state != State::INFECTED) continue;
                float dx = people[i].x - people[j].x;
                float dy = people[i].y - people[j].y;
                if (dx*dx + dy*dy < r2 && rnd(rng) < params.infect_prob) {
                    people[i].state = State::EXPOSED;
                    people[i].timer = params.expose_duration;
                    break;
                }
            }
        }
    }

    void _tick_timers_seq() {
        for (auto& p : people) {
            if (p.timer <= 0) continue;
            if (--p.timer == 0) {
                if      (p.state == State::EXPOSED)  { p.state = State::INFECTED; p.timer = params.infect_duration; }
                else if (p.state == State::INFECTED)   p.state = State::RECOVERED;
            }
        }
    }

    // ══════════════════════════════════════════════════════════════
    //  PARALLEL path  (OpenMP + optional OpenCL)
    // ══════════════════════════════════════════════════════════════
    void _step_parallel() {
        auto t0 = std::chrono::high_resolution_clock::now();
        _move_omp();

        if (params.use_opencl && gpu.available)
            gpu.run_infection(people, params);   // Intel GPU kernel
        else
            _infect_omp();

        _tick_timers_omp();
        auto t1 = std::chrono::high_resolution_clock::now();
        stats.omp_time =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void _move_omp() {
        int n = (int)people.size();
        unsigned seed_base = rng();   // one seed per frame

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            auto& p = people[i];
            if (p.isolated) continue;

            // Thread-local RNG seeded per-person
            std::mt19937 lr(seed_base ^ (unsigned)(i * 2654435761u));
            std::uniform_real_distribution<float> rnd(-0.3f, 0.3f);
            p.vx += rnd(lr); p.vy += rnd(lr);
            _clamp_speed(p);
            _bounce(p);
        }
    }

    void _infect_omp() {
        int n  = (int)people.size();
        float r2 = params.infect_radius * params.infect_radius;

        // Snapshot infected positions (read-only during parallel loop)
        std::vector<float> ix, iy;
        ix.reserve(256); iy.reserve(256);
        for (auto& p : people)
            if (p.state == State::INFECTED) { ix.push_back(p.x); iy.push_back(p.y); }

        int ni = (int)ix.size();

        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            if (people[i].state != State::SUSCEPTIBLE) continue;

            std::mt19937 lr(42u ^ (unsigned)i);
            std::uniform_real_distribution<float> rnd(0.0f, 1.0f);
            float px = people[i].x, py = people[i].y;

            for (int j = 0; j < ni; j++) {
                float dx = px - ix[j], dy = py - iy[j];
                if (dx*dx + dy*dy < r2 && rnd(lr) < params.infect_prob) {
                    // Each i is unique → no data race, no critical needed
                    people[i].state = State::EXPOSED;
                    people[i].timer = params.expose_duration;
                    break;
                }
            }
        }
    }

    void _tick_timers_omp() {
        int n = (int)people.size();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            auto& p = people[i];
            if (p.timer <= 0) continue;
            if (--p.timer == 0) {
                if      (p.state == State::EXPOSED)  { p.state = State::INFECTED; p.timer = params.infect_duration; }
                else if (p.state == State::INFECTED)   p.state = State::RECOVERED;
            }
        }
    }

    // ── Helpers ───────────────────────────────────────────────────
    inline void _clamp_speed(Person& p) {
        float spd = std::sqrt(p.vx*p.vx + p.vy*p.vy);
        if (spd > params.speed) { p.vx = p.vx/spd*params.speed; p.vy = p.vy/spd*params.speed; }
        p.x += p.vx; p.y += p.vy;
    }

    inline void _bounce(Person& p) {
        if (p.x < 0.f)         { p.x = 0.f;          p.vx =  std::abs(p.vx); }
        if (p.x > (float)SIM_W){ p.x = (float)SIM_W; p.vx = -std::abs(p.vx); }
        if (p.y < 0.f)         { p.y = 0.f;           p.vy =  std::abs(p.vy); }
        if (p.y > (float)WIN_H){ p.y = (float)WIN_H;  p.vy = -std::abs(p.vy); }
    }
};