// Convert a Qualcomm SNPE .dlc container back into an ONNX model.
#include <cstdio>
#include <cstring>
#include <string>

#include "dlc_read.hpp"
#include "dlc_to_onnx.hpp"
#include "dlc_v3norm.hpp"

using namespace dlcflat;

static void usage() {
    std::fprintf(stderr,
        "usage: dlc2onnx <model.dlc> [-o out.onnx] [--opset N] [--graph N]\n"
        "                [--keep-quant] [--nchw-io] [--no-fold] [-q]\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string in = argv[1], out;
    onnxconv::Options opt;
    size_t graph = 0;
    bool quiet = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) out = argv[++i];
        else if (a == "--opset" && i + 1 < argc) opt.opset = std::atoi(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) graph = (size_t)std::atoi(argv[++i]);
        else if (a == "--keep-quant") opt.dequantize = false;
        else if (a == "--nchw-io") opt.nchw_io = true;
        else if (a == "--no-fold") opt.fold = false;
        else if (a == "-q" || a == "--quiet") quiet = true;
        else { usage(); return 2; }
    }
    if (out.empty()) {
        const size_t dot = in.rfind('.');
        out = (dot == std::string::npos ? in : in.substr(0, dot)) + ".onnx";
    }

    try {
        const Model m = dlc_load_file(in);
        onnxconv::Report rep;
        const Bytes blob = dlc_to_onnx(m, graph, opt, &rep);
        write_file(out, blob);
        if (!quiet) {
            std::printf("%s  (dlc v%d.%d, %s %s)\n", in.c_str(), m.major,
                        m.minor, m.source().c_str(),
                        m.converter_version().c_str());
            std::printf("  %zu DLC nodes -> %zu ONNX nodes, %zu initializers\n",
                        rep.nodes_in, rep.nodes_out, rep.initializers);
            std::printf("  inputs  :");
            for (const std::string& s : rep.inputs) std::printf(" %s", s.c_str());
            std::printf("\n  outputs :");
            for (const std::string& s : rep.outputs) std::printf(" %s", s.c_str());
            std::printf("\n  wrote %s (%zu bytes)\n", out.c_str(), blob.size());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
