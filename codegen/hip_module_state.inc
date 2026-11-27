struct ModuleSlot {
    std::mutex mutex;
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    std::optional<bool> supported;
};

static constexpr int kFastDeviceSlots = 64;
static std::atomic<hipFunction_t> fast_functions[kFastDeviceSlots]{};
static std::atomic<int8_t> fast_supported[kFastDeviceSlots]{};
static ModuleSlot fast_slots[kFastDeviceSlots];

static std::mutex modules_mutex;
static std::unordered_map<int, ModuleSlot> modules;
static thread_local const char *launch_phase = "not_called";

static ModuleSlot &module_slot(int device) {
    if (device >= 0 && device < kFastDeviceSlots) {
        return fast_slots[device];
    }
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
        bool ok = std::strncmp(arch, target_arch, length) == 0
            && (arch[length] == '\0' || arch[length] == ':');
        slot.supported = ok;
        if (device >= 0 && device < kFastDeviceSlots) {
            fast_supported[device].store(ok ? 1 : -1, std::memory_order_release);
        }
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
    if (device < kFastDeviceSlots) {
        int8_t cached = fast_supported[device].load(std::memory_order_acquire);
        if (cached != 0) {
            return cached > 0;
        }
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
    if (device >= 0 && device < kFastDeviceSlots) {
        hipFunction_t cached = fast_functions[device].load(std::memory_order_acquire);
        if (cached != nullptr) {
            *function = cached;
            return hipSuccess;
        }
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
        if (device >= 0 && device < kFastDeviceSlots) {
            fast_functions[device].store(kernel, std::memory_order_release);
        }
    }
    *function = slot.function;
    return hipSuccess;
}
