// Standalone test extension. No registration into deep_gemm._C.
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>
#include <c10/core/DeviceGuard.h>
#include <atomic>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <deep_jit/backend/ascend/backend.hpp>
#include <hccl/hccl_comm.h>
#include <comm_scenario_test/channels.hpp>
#include <comm_scenario_test/layout.hpp>
#include <comm_scenario_test/clock_kernel.hpp>

namespace comm_scenario_test {
namespace py = pybind11;
using TestJIT = deep_jit::Runtime<deep_jit::Ascend>;
static std::optional<deep_jit::Config> jit_config;
static std::unique_ptr<TestJIT> test_jit;

static TestJIT& jit() {
    TORCH_CHECK(jit_config.has_value(), "initialize the test extension first");
    if (!test_jit) {
        test_jit = std::make_unique<TestJIT>(*jit_config);
        test_jit->default_compiler_options.extra_bisheng_flags.emplace_back("--cce-disable-vf-stack-reserved-ubuf");
        test_jit->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
    }
    return *test_jit;
}

// The Tensor is borrowed from the existing public native SymmBuffer API. Its
// Tensor owner retains the native allocation lease, including when the Python
// SymmBuffer wrapper is collected. Test queues use a separate registration/tag.
struct TestBuffer {
    torch::Tensor buffer, buffer_offsets;
    std::vector<int64_t> buffer_ptrs;
    std::unique_ptr<TestChannels> scenario_urma;
    std::string group_name, memory_tag;
    uint32_t rank;

    TestBuffer(uint32_t rank, const std::string& group, torch::Tensor storage,
               const std::vector<int64_t>& pointers)
        : buffer(std::move(storage)), buffer_ptrs(pointers), group_name(group), rank(rank) {
        const auto world = buffer_ptrs.size();
        TORCH_CHECK(buffer.device().type() == c10::DeviceType::PrivateUse1 and
                    buffer.scalar_type() == torch::kInt8 and buffer.dim() == 1 and buffer.is_contiguous() and
                    world >= 2 and world <= 64 and rank < world and
                    reinterpret_cast<uintptr_t>(buffer.data_ptr()) == static_cast<uint64_t>(buffer_ptrs[rank]),
                    "expected the native SymmBuffer tensor and its peer pointers");
        const c10::DeviceGuard guard(buffer.device());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64))
                             .sub_(buffer_ptrs[rank]).to(buffer.device());
        static std::atomic<uint32_t> sequence = 0;
        memory_tag = "comm_scenario_test_" + std::to_string(sequence.fetch_add(1));
    }

    ~TestBuffer() {
        // Retire work before channels or their separately registered memory die.
        const c10::DeviceGuard guard(buffer.device());
        aclrtSynchronizeDevice();
        scenario_urma.reset();
    }
};

static void launch(void* buffer, int64_t* offsets, void* channels, int64_t* operations,
                   int64_t* bounds, uint32_t rank, uint32_t world, bool read, uint64_t pause_cycles,
                   uint32_t row_bytes, int32_t six, uint32_t num_owners, uint32_t builder,
                   bool force_urma, int64_t* trace) {
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags.emplace_back("-std=c++17");
    const auto kernel = jit().compile("comm_scenario_test", std::format(R"(
#include <comm_scenario_test/kernel.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&comm_scenario_test::run<{}, {}, {}>);
}}
)", world, read ? "true" : "false", builder), options);
    jit().launch(kernel, {.stream = c10_npu::getCurrentNPUStream(), .num_blocks = num_owners,
                         .num_ubuf_bytes = kUBBytes},
                 buffer, offsets, channels, operations, bounds, rank, pause_cycles, row_bytes,
                 six, num_owners, trace, force_urma);
}

namespace clock_align {
static auto compile_sync() {
    return jit().compile("comm_test_clock_sync", R"(
#include <comm_scenario_test/clock_kernel.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&comm_scenario_test::clock_align::clock_sync_impl<>);
}
)");
}
static auto compile_sleep_until() {
    return jit().compile("comm_test_clock_release", R"(
#include <comm_scenario_test/clock_kernel.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&comm_scenario_test::clock_align::clock_sleep_until_impl<>);
}
)");
}
static void launch_sync(void* mailboxes, int64_t* offsets, uint32_t rank, uint32_t world, int64_t* samples) {
    jit().launch(compile_sync(), {.stream = c10_npu::getCurrentNPUStream(), .num_blocks = 1},
                 mailboxes, offsets, rank, world, samples);
}
static void launch_sleep_until(uint64_t deadline, int64_t* cycles) {
    jit().launch(compile_sleep_until(), {.stream = c10_npu::getCurrentNPUStream(), .num_blocks = 1}, deadline, cycles);
}
} // namespace clock_align
} // namespace comm_scenario_test

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace comm_scenario_test;
    m.doc() = "Isolated communication scenario test operators";
    m.def("_dispatch96", [](const TestBuffer& h, torch::Tensor trace, uint32_t mode, uint32_t slots,
                            uint32_t grouped, uint32_t pack, uint32_t lane, uint32_t window, uint32_t probe) {
        TORCH_CHECK(h.buffer_ptrs.size()==64 && h.buffer.numel()>=16*1024*1024 &&
                    trace.device()==h.buffer.device() && trace.is_contiguous() && trace.scalar_type()==torch::kInt64 &&
                    trace.numel()==64*9*12, "invalid BS96 storage");
        TORCH_CHECK(mode<=24 && slots>=2 && slots<=8 && (pack==1 || pack==2) &&
                    lane<=2 && window<=9 && probe<=1, "invalid BS96 options");
        TORCH_CHECK(pack==1 || (mode==2 || mode==3), "pack2 requires URMA");
        TORCH_CHECK(mode<2 || (mode>=5 && mode<=14) || h.scenario_urma, "missing URMA channels");
        TORCH_CHECK(mode>=14 ? (grouped==0 || (grouped>=8 && grouped<=28 && grouped%4==0)) :
                    (mode<6 ? grouped<3 : grouped==0), "invalid BS96 owner split");
        TORCH_CHECK(mode<14 || (window>=2 && !probe), "split mode needs a window >= 2 and light counters");
        const c10::DeviceGuard guard(h.buffer.device());
        deep_jit::ascend::CompilerOptions opt;
        opt.extra_bisheng_flags.emplace_back("-std=c++17");
        auto kernel=jit().compile("dispatch96",R"(
#include <comm_scenario_test/dispatch96.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&comm_scenario_test::d96::run<64>);
}
)",opt);
        if (!window) return; // compile only, before the timed collective
        jit().launch(kernel,{.stream=c10_npu::getCurrentNPUStream(),.num_blocks=64,.num_ubuf_bytes=kUBBytes},
                     h.buffer.data_ptr(),h.buffer_offsets.data_ptr<int64_t>(),
                     h.scenario_urma ? h.scenario_urma->device_channels : nullptr,
                     trace.data_ptr<int64_t>(),h.rank,mode,slots,grouped,pack,lane,window,probe);
    });
    m.def("_dynamic96", [](const TestBuffer& h, torch::Tensor trace, uint32_t mode, uint32_t slots,
                            uint32_t grouped, uint32_t pack, uint32_t lane, uint32_t window, uint32_t probe) {
        TORCH_CHECK(h.buffer_ptrs.size()==64 && h.buffer.numel()>=400*1024*1024 &&
                    trace.device()==h.buffer.device() && trace.is_contiguous() && trace.scalar_type()==torch::kInt64 &&
                    trace.numel()==64*9*12, "invalid BS96 storage");
        TORCH_CHECK(mode<=3 && slots>=2 && slots<=8 && grouped<=2 && (pack==1 || pack==2) &&
                    lane<=2 && window<=9 && probe<=3, "invalid dynamic BS96 options");
        TORCH_CHECK(mode<2 || h.scenario_urma, "missing URMA channels");
        const c10::DeviceGuard guard(h.buffer.device());
        deep_jit::ascend::CompilerOptions opt;
        opt.extra_bisheng_flags.emplace_back("-std=c++17");
        auto kernel=jit().compile("dynamic96",R"(
#include <comm_scenario_test/dynamic96.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&comm_scenario_test::dyn96::run<64>);
}
)",opt);
        if (!window) return; // compile only, before the timed collective
        jit().launch(kernel,{.stream=c10_npu::getCurrentNPUStream(),.num_blocks=64,.num_ubuf_bytes=kUBBytes},
                     h.buffer.data_ptr(),h.buffer_offsets.data_ptr<int64_t>(),
                     h.scenario_urma ? h.scenario_urma->device_channels : nullptr,
                     trace.data_ptr<int64_t>(),h.rank,mode,slots,grouped,pack,lane,window,probe);
    });
    m.def("init", [](const std::string& repo, const std::string& tests, const std::string& signature) {
        TORCH_CHECK(!jit_config.has_value(), "test extension already initialized");
        const auto root = std::filesystem::absolute(repo).lexically_normal();
        const auto test_root = std::filesystem::absolute(tests).lexically_normal();
        jit_config.emplace(test_root, "COMM_SCENARIO_TEST", signature,
            std::vector<std::filesystem::path>{test_root / "native/include", root / "deep_gemm/include"},
            std::vector<std::string>{"comm_scenario_test/", "deep_gemm/"});
    });
    py::class_<TestBuffer>(m, "ScenarioBuffer")
        .def(py::init<uint32_t, const std::string&, torch::Tensor, const std::vector<int64_t>&>())
        .def_readonly("buffer", &TestBuffer::buffer)
        .def_readonly("buffer_ptrs", &TestBuffer::buffer_ptrs);
    m.def("_prepare_comm_scenario", [](TestBuffer& handle, const std::vector<uint32_t>& hosts,
                                        uint32_t six, uint32_t two) {
        TORCH_CHECK((six == 0 and two == 0) or (six > 0 and six + two <= 64), "invalid scenario jetty counts");
        const c10::DeviceGuard guard(handle.buffer.device());
        TORCH_CHECK(handle.scenario_urma == nullptr, "scenario channels already prepared");
        HcclComm comm = nullptr;
        COMM_TEST_HCOMM_CHECK(HcclCommGetHandleWithName(handle.group_name.c_str(), &comm));
        handle.scenario_urma = std::make_unique<TestChannels>(
            comm, handle.buffer.data_ptr(), handle.buffer.nbytes(), handle.rank, handle.buffer_ptrs.size(),
            six + two == 0 ? deep_gemm::kNumAICores : six + two, handle.memory_tag, hosts, six, two);
        return std::vector<uint32_t>{handle.scenario_urma->channel_counts[0],
                                     handle.scenario_urma->channel_counts[1]};
    });
    // Private workload entry for tests/comm_scenarios; reuse the existing buffer lease.
    m.def("_run_comm_scenario", [](const TestBuffer& handle, const torch::Tensor& operations,
                                    const torch::Tensor& bounds, uint32_t rank, bool read,
                                    bool use_urma, uint64_t pause_cycles, uint32_t row_bytes,
                                    int32_t six, uint32_t builder, bool force_urma, const torch::Tensor& trace) {
        const auto world = handle.buffer_ptrs.size();
        TORCH_CHECK(((force_urma and world >= 2 and world <= 64) or world == 8 or world == 64) and rank < world and
                    reinterpret_cast<uintptr_t>(handle.buffer.data_ptr()) ==
                        static_cast<uint64_t>(handle.buffer_ptrs[rank]), "invalid scenario rank/world");
        TORCH_CHECK(not use_urma or handle.scenario_urma != nullptr, "prepare native URMA first");
        TORCH_CHECK(operations.device() == handle.buffer.device() and operations.is_contiguous() and
                    operations.scalar_type() == torch::kInt64 and operations.dim() == 2 and operations.size(1) == 6,
                    "expected an int64 [operations, 6] device table");
        TORCH_CHECK(bounds.device() == handle.buffer.device() and bounds.is_contiguous() and
                    bounds.scalar_type() == torch::kInt64 and bounds.dim() == 1 and
                    bounds.numel() >= 2 and bounds.numel() <= 72, "expected one operation interval per native owner");
        const c10::DeviceGuard guard(handle.buffer.device());
        TORCH_CHECK(trace.device() == handle.buffer.device() and trace.is_contiguous() and
                    trace.scalar_type() == torch::kInt64 and trace.dim() == 2 and
                    trace.size(0) == bounds.numel() - 1 and trace.size(1) == 10,
                    "expected int64 [owners, 10] trace");
        TORCH_CHECK(builder <= 2 and row_bytes > 0 and row_bytes <= 20480 and row_bytes % 16 == 0,
                    "invalid scenario descriptor configuration");
        auto* channels = handle.scenario_urma.get();
        launch(handle.buffer.data_ptr(), handle.buffer_offsets.data_ptr<int64_t>(),
            use_urma ? channels->device_channels : nullptr,
            operations.data_ptr<int64_t>(), bounds.data_ptr<int64_t>(), rank, world, read, pause_cycles, row_bytes, six,
            static_cast<uint32_t>(bounds.numel() - 1), builder, force_urma, trace.data_ptr<int64_t>());
    });
    m.attr("_clock_align_mailbox_bytes") = sizeof(clock_align::Mailbox);
    m.attr("_clock_align_samples") = clock_align::kSamples;
    m.def("_clock_align_warmup", [] {
        clock_align::compile_sync();
        clock_align::compile_sleep_until();
    });
    m.def("_clock_align_sample", [](const TestBuffer& handle, uint32_t rank, const torch::Tensor& samples) {
        const auto& buffer = handle.buffer;
        const auto world = handle.buffer_ptrs.size();
        TORCH_CHECK(rank < world and world <= 64 and
                    buffer.nbytes() == world * sizeof(clock_align::Mailbox) and
                    reinterpret_cast<uintptr_t>(buffer.data_ptr()) == static_cast<uint64_t>(handle.buffer_ptrs[rank]),
                    "clock-align requires a dedicated symmetric mailbox and its local rank");
        TORCH_CHECK(samples.device() == buffer.device() and samples.is_contiguous() and
                    samples.scalar_type() == torch::kInt64 and samples.dim() == 2 and
                    samples.size(0) == clock_align::kSamples and samples.size(1) == clock_align::kSampleWords,
                    "invalid clock-align sample tensor");
        const c10::DeviceGuard guard(buffer.device());
        clock_align::launch_sync(buffer.data_ptr(), handle.buffer_offsets.data_ptr<int64_t>(), rank,
                                 static_cast<uint32_t>(world), samples.data_ptr<int64_t>());
    });
    m.def("_clock_align_sleep_until", [](uint64_t deadline, const torch::Tensor& cycles) {
        TORCH_CHECK(cycles.device().type() == c10::DeviceType::PrivateUse1 and cycles.is_contiguous() and
                    cycles.scalar_type() == torch::kInt64 and cycles.dim() == 1 and cycles.numel() == 2,
                    "invalid clock-align release tensor");
        const c10::DeviceGuard guard(cycles.device());
        clock_align::launch_sleep_until(deadline, cycles.data_ptr<int64_t>());
    });
}
