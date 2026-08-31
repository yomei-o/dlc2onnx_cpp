// Convert an ONNX model into a Qualcomm SNPE .dlc container.
#include <cstdio>
#include <string>

#include "dlc_read.hpp"
#include "dlc_v3norm.hpp"
#include "dlc_write.hpp"
#include "onnx_read.hpp"
#include "onnx_to_dlc.hpp"

using namespace dlcflat;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: onnx2dlc <model.onnx> [-o out.dlc] [-q]\n");
        return 2;
    }
    std::string in = argv[1], out;
    bool quiet = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) out = argv[++i];
        else if (a == "-q" || a == "--quiet") quiet = true;
    }
    if (out.empty()) {
        const size_t dot = in.rfind('.');
        out = (dot == std::string::npos ? in : in.substr(0, dot)) + ".dlc";
    }

    try {
        onnxin::Model src;
        onnxin::load_into(src, read_file(in));
        todlc::Report rep;
        const Model model = onnx_to_dlc(src, &rep);
        const Bytes blob = dlc_dumps(model);
        write_file(out, blob);
        if (!quiet) {
            std::printf("%s  (opset %lld, producer %s)\n", in.c_str(),
                        (long long)src.opset,
                        src.producer.empty() ? "?" : src.producer.c_str());
            std::printf("  %zu ONNX nodes -> %zu DLC nodes, %zu tensors, "
                        "%zu constants folded\n",
                        rep.nodes_in, rep.nodes_out, rep.tensors,
                        rep.folded_constants);
            std::printf("  inputs  :");
            for (const Tensor* t : model.graphs[0].inputs())
                std::printf(" %s", t->name.c_str());
            std::printf("\n  wrote %s (%zu bytes)\n", out.c_str(), blob.size());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
