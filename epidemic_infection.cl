// epidemic_infection.cl
// Intel GPU OpenCL kernel — parallel infection spread check
// Each work-item = one susceptible person checking all infected

__kernel void check_infection(
    __global const float* px,
    __global const float* py,
    __global const int*   states,
    __global       int*   new_states,
    __global       int*   timers,
    const int   n,
    const float radius,
    const float prob_seed,
    const int   infect_dur,
    const int   expose_dur
) {
    int i = get_global_id(0);
    if (i >= n) return;

    new_states[i] = states[i];
    if (states[i] != 0) return;   // 0 = SUSCEPTIBLE

    float ix = px[i], iy = py[i];
    float r2 = radius * radius;

    for (int j = 0; j < n; j++) {
        if (states[j] != 2) continue;   // 2 = INFECTED
        float dx = ix - px[j];
        float dy = iy - py[j];
        if (dx*dx + dy*dy < r2) {
            // Deterministic pseudo-random per (i,j) pair
            uint h = (uint)(i * 2654435761u ^ j * 2246822519u);
            float rnd = (float)(h & 0xFFFFFF) / (float)0xFFFFFF;
            if (rnd < prob_seed) {
                new_states[i] = 1;    // 1 = EXPOSED
                timers[i]     = expose_dur;
            }
            break;
        }
    }
}
