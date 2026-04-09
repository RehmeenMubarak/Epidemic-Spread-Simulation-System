#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <string>

#include "include/config.h"
#include "include/simulation.h"
#include "include/renderer.h"

void mpi_worker(int rank, int size);
void mpi_root  (int rank, int size);

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    std::cout << "  Parallel Epidemic Simulation  |  FA23-BSE-160\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    std::cout << "[MPI] Process " << rank << " of " << size << "\n";

    if (rank == 0) mpi_root(rank, size);
    else           mpi_worker(rank, size);

    MPI_Finalize();
    return 0;
}

// ─── Rank 0 — UI + simulation ────────────────────────────────────
void mpi_root(int rank, int size) {
    SimParams params;
    params.population       = DEFAULT_POP;
    params.initial_infected = 5;
    params.use_openmp       = true;
    params.use_opencl       = false;

    Simulation sim;
    Renderer   renderer;

    // Try OpenCL — will work if compiled with -DCL_AVAILABLE -lOpenCL
    if (sim.gpu.init("kernels/epidemic_infection.cl")) {
        std::cout << "[OpenCL] GPU active: " << sim.gpu.device_name << "\n";
        params.use_opencl = true;
        renderer.btn_gpu.active = true;
    } else {
        std::cout << "[OpenCL] GPU unavailable — using CPU\n";
    }

    std::cout << "[OpenMP] Threads: " << omp_get_max_threads() << "\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";

    sim.init(params);

    bool restart = false;
    while (renderer.window.isOpen()) {

        if (!renderer.handle_events(sim, params, restart)) {
            int stop = -1;
            for (int r = 1; r < size; r++)
                MPI_Send(&stop, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
            break;
        }

        if (restart) {
            sim.init(params);
            restart = false;
        }

        // MPI: broadcast infected count to all worker ranks
        if (size > 1) {
            int inf = sim.stats.infected;
            MPI_Bcast(&inf, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }

        sim.step();
        renderer.draw(sim);
    }
}

// ─── Rank > 0 — worker ───────────────────────────────────────────
void mpi_worker(int rank, int size) {
    std::cout << "[MPI] Worker " << rank << " ready\n";
    while (true) {
        int inf = 0;
        MPI_Bcast(&inf, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (inf == -1) break;
    }
    std::cout << "[MPI] Worker " << rank << " done\n";
}
