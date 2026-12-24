"""Build just the scan kernel used by the WD-XSS branch."""

from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

flags = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math"]
flags.extend(
    "-U__CUDA_NO_" + t + "_" + op + "__"
    for t in ("HALF", "BFLOAT16", "BFLOAT162")
    for op in ("OPERATORS", "CONVERSIONS")
)
sources = ["selective_scan.cpp", "selective_scan_core_fwd.cu", "selective_scan_core_bwd.cu"]
setup(
    name="wfs-selective-scan",
    version="0.0.2",
    packages=[],
    ext_modules=[
        CUDAExtension(
            "selective_scan_cuda_core",
            sources,
            include_dirs=[str(Path(__file__).resolve().parent)]
            + [
                str(d) for d in (Path(torch.__file__).resolve().parents[1] / "nvidia").glob("*/include")
            ],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
