struct ModuleSlot {
    std::mutex mutex;
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    std::optional<bool> supported;
};

static std::mutex modules_mutex;
static std::unordered_map<int, ModuleSlot> modules;
static thread_local const char *launch_phase = "not_called";

static ModuleSlot &module_slot(int device) {
    std::lock_guard<std::mutex> lock(modules_mutex);
    return modules[device];
}

static hipError_t check_target(int device, ModuleSlot &slot) {
    if (!slot.supported.has_value()) {
        hipDeviceProp_t properties{};
        launch_phase = "hipGetDeviceProperties";
        auto status = hipGetDeviceProperties(&properties, device);
        if (status != hipSuccess) {
            return status;
        }
        constexpr auto length = sizeof(target_arch) - 1;
        const char *arch = properties.gcnArchName;
        slot.supported = std::strncmp(arch, target_arch, length) == 0
            && (arch[length] == '\0' || arch[length] == ':');
    }
    if (!*slot.supported) {
        launch_phase = "device_architecture";
        return hipErrorNoBinaryForGpu;
    }
    return hipSuccess;
}

static bool target_supported(int device) {
    if (device < 0) {
        return false;
    }
    auto &slot = module_slot(device);
    std::lock_guard<std::mutex> lock(slot.mutex);
    return check_target(device, slot) == hipSuccess;
}

static hipError_t function_for_device(hipFunction_t *function) {
    int device;
    launch_phase = "hipGetDevice";
    auto status = hipGetDevice(&device);
    if (status != hipSuccess) {
        return status;
    }
    auto &slot = module_slot(device);
    std::lock_guard<std::mutex> lock(slot.mutex);
    if (!slot.function) {
        status = check_target(device, slot);
        if (status != hipSuccess) {
            return status;
        }
        hipModule_t module;
        launch_phase = "hipModuleLoadData";
        status = hipModuleLoadData(&module, image);
        if (status != hipSuccess) {
            return status;
        }
        hipFunction_t kernel;
        launch_phase = "hipModuleGetFunction";
        status = hipModuleGetFunction(&kernel, module, entry);
        if (status != hipSuccess) {
            (void)hipModuleUnload(module);
            return status;
        }
        slot.module = module;
        slot.function = kernel;
    }
    *function = slot.function;
    return hipSuccess;
}
