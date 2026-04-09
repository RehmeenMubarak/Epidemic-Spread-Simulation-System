#pragma once
// ─────────────────────────────────────────────────────────────────
//  opencl_manager.h
//  Detects Intel GPU via OpenCL ICD (installed via pacman or Intel
//  OpenCL runtime). Gracefully disabled if OpenCL not present.
// ─────────────────────────────────────────────────────────────────

#include "person.h"
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>

// ── OpenCL detection ─────────────────────────────────────────────
// Compile with -DCL_AVAILABLE -lOpenCL to enable GPU path.
// Without it the class compiles fine but always reports unavailable.
#if defined(CL_AVAILABLE)
    #define CL_TARGET_OPENCL_VERSION 120
    #ifdef _WIN32
        #include <CL/cl.h>
    #else
        #include <OpenCL/cl.h>
    #endif
    #define _USE_CL 1
#else
    #define _USE_CL 0
#endif

class OpenCLManager {
public:
    bool        available   = false;
    std::string device_name = "Not available";
    std::string platform_name = "";

    // ── Init: find best OpenCL device ────────────────────────────
    bool init(const std::string& kernel_path) {
#if _USE_CL
        // 1. Enumerate platforms
        cl_uint np = 0;
        if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) {
            std::cout << "[OpenCL] No platforms found\n";
            return false;
        }
        std::vector<cl_platform_id> plats(np);
        clGetPlatformIDs(np, plats.data(), nullptr);

        // 2. Prefer Intel platform, then any GPU, fallback CPU
        cl_platform_id best_plat = nullptr;
        cl_device_id   best_dev  = nullptr;
        bool           is_gpu    = false;

        for (auto& pl : plats) {
            char pn[256] = {};
            clGetPlatformInfo(pl, CL_PLATFORM_NAME, sizeof(pn), pn, nullptr);
            std::string pstr(pn);

            // Try GPU first on this platform
            cl_uint nd = 0;
            if (clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd)
                    == CL_SUCCESS && nd > 0) {
                std::vector<cl_device_id> devs(nd);
                clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
                // Prefer Intel GPU
                for (auto& d : devs) {
                    char dn[256] = {};
                    clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(dn), dn, nullptr);
                    std::string ds(dn);
                    if (ds.find("Intel") != std::string::npos
                        || pstr.find("Intel") != std::string::npos) {
                        best_plat = pl; best_dev = d; is_gpu = true;
                        platform_name = pstr;
                        goto found;
                    }
                }
                // Any GPU
                if (!best_dev || !is_gpu) {
                    best_plat = pl; best_dev = devs[0]; is_gpu = true;
                    platform_name = pstr;
                }
            }
        }

        // Fallback: CPU OpenCL
        if (!best_dev) {
            for (auto& pl : plats) {
                cl_uint nd = 0;
                if (clGetDeviceIDs(pl, CL_DEVICE_TYPE_CPU, 0, nullptr, &nd)
                        == CL_SUCCESS && nd > 0) {
                    std::vector<cl_device_id> devs(nd);
                    clGetDeviceIDs(pl, CL_DEVICE_TYPE_CPU, nd, devs.data(), nullptr);
                    best_plat = pl; best_dev = devs[0];
                    char pn[256]={};
                    clGetPlatformInfo(pl,CL_PLATFORM_NAME,sizeof(pn),pn,nullptr);
                    platform_name = std::string(pn);
                    break;
                }
            }
        }

        found:
        if (!best_dev) {
            std::cout << "[OpenCL] No usable device found\n";
            return false;
        }

        // 3. Get device name
        {
            char dn[256] = {};
            clGetDeviceInfo(best_dev, CL_DEVICE_NAME, sizeof(dn), dn, nullptr);
            device_name = std::string(dn);
        }

        // 4. Create context + queue
        cl_int err = 0;
        ctx_  = clCreateContext(nullptr, 1, &best_dev, nullptr, nullptr, &err);
        if (err != CL_SUCCESS) { std::cout << "[OpenCL] Context failed\n"; return false; }
        que_  = clCreateCommandQueue(ctx_, best_dev, 0, &err);
        if (err != CL_SUCCESS) { std::cout << "[OpenCL] Queue failed\n";   return false; }
        dev_  = best_dev;

        // 5. Load & build kernel
        std::ifstream kf(kernel_path);
        if (!kf.is_open()) {
            std::cout << "[OpenCL] Cannot open: " << kernel_path << "\n";
            return false;
        }
        std::stringstream ss; ss << kf.rdbuf();
        std::string src = ss.str();
        const char* sc  = src.c_str();
        size_t      sl  = src.size();

        prog_ = clCreateProgramWithSource(ctx_, 1, &sc, &sl, &err);
        err   = clBuildProgram(prog_, 1, &dev_, "-cl-std=CL1.2", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            char log[8192] = {};
            clGetProgramBuildInfo(prog_, dev_,
                CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            std::cerr << "[OpenCL Build]\n" << log << "\n";
            return false;
        }

        kern_ = clCreateKernel(prog_, "check_infection", &err);
        if (err != CL_SUCCESS) { std::cout << "[OpenCL] Kernel create failed\n"; return false; }

        available = true;
        std::cout << "[OpenCL] Device : " << device_name    << "\n";
        std::cout << "[OpenCL] Platform: " << platform_name << "\n";
        return true;
#else
        (void)kernel_path;
        std::cout << "[OpenCL] Not compiled in (add -DCL_AVAILABLE -lOpenCL)\n";
        return false;
#endif
    }

    // ── Run GPU infection kernel ──────────────────────────────────
    void run_infection(std::vector<Person>& people, const SimParams& p) {
#if _USE_CL
        if (!available) return;
        int n = (int)people.size();

        std::vector<float> px(n), py(n);
        std::vector<int>   st(n), nst(n), tm(n);
        for (int i = 0; i < n; i++) {
            px[i]  = people[i].x;
            py[i]  = people[i].y;
            st[i]  = nst[i] = (int)people[i].state;
            tm[i]  = people[i].timer;
        }

        size_t fsz = n * sizeof(float);
        size_t isz = n * sizeof(int);

        cl_mem bpx  = clCreateBuffer(ctx_, CL_MEM_READ_ONLY |CL_MEM_COPY_HOST_PTR, fsz, px.data(),  nullptr);
        cl_mem bpy  = clCreateBuffer(ctx_, CL_MEM_READ_ONLY |CL_MEM_COPY_HOST_PTR, fsz, py.data(),  nullptr);
        cl_mem bst  = clCreateBuffer(ctx_, CL_MEM_READ_ONLY |CL_MEM_COPY_HOST_PTR, isz, st.data(),  nullptr);
        cl_mem bnst = clCreateBuffer(ctx_, CL_MEM_READ_WRITE|CL_MEM_COPY_HOST_PTR, isz, nst.data(), nullptr);
        cl_mem btm  = clCreateBuffer(ctx_, CL_MEM_READ_WRITE|CL_MEM_COPY_HOST_PTR, isz, tm.data(),  nullptr);

        clSetKernelArg(kern_, 0, sizeof(cl_mem), &bpx);
        clSetKernelArg(kern_, 1, sizeof(cl_mem), &bpy);
        clSetKernelArg(kern_, 2, sizeof(cl_mem), &bst);
        clSetKernelArg(kern_, 3, sizeof(cl_mem), &bnst);
        clSetKernelArg(kern_, 4, sizeof(cl_mem), &btm);
        clSetKernelArg(kern_, 5, sizeof(int),    &n);
        clSetKernelArg(kern_, 6, sizeof(float),  &p.infect_radius);
        clSetKernelArg(kern_, 7, sizeof(float),  &p.infect_prob);
        clSetKernelArg(kern_, 8, sizeof(int),    &p.infect_duration);
        clSetKernelArg(kern_, 9, sizeof(int),    &p.expose_duration);

        size_t gs = (size_t)n;
        clEnqueueNDRangeKernel(que_, kern_, 1, nullptr, &gs,
                               nullptr, 0, nullptr, nullptr);
        clFinish(que_);

        clEnqueueReadBuffer(que_, bnst, CL_TRUE, 0, isz, nst.data(), 0, nullptr, nullptr);
        clEnqueueReadBuffer(que_, btm,  CL_TRUE, 0, isz, tm.data(),  0, nullptr, nullptr);

        for (int i = 0; i < n; i++) {
            if (st[i] != nst[i]) {
                people[i].state = (State)nst[i];
                people[i].timer = tm[i];
            }
        }

        clReleaseMemObject(bpx); clReleaseMemObject(bpy);
        clReleaseMemObject(bst); clReleaseMemObject(bnst);
        clReleaseMemObject(btm);
#endif
    }

    ~OpenCLManager() {
#if _USE_CL
        if (kern_) clReleaseKernel(kern_);
        if (prog_) clReleaseProgram(prog_);
        if (que_)  clReleaseCommandQueue(que_);
        if (ctx_)  clReleaseContext(ctx_);
#endif
    }

private:
#if _USE_CL
    cl_device_id     dev_  = nullptr;
    cl_context       ctx_  = nullptr;
    cl_command_queue que_  = nullptr;
    cl_program       prog_ = nullptr;
    cl_kernel        kern_ = nullptr;
#endif
};
