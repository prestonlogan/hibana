"""Build an sdist and its wheel, then check installed runtime assets offline.

Run in the prepared CPU environment. Temporary builds and installation do not
need a GPU, network or editable/source-tree imports in the installed probes.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def run(args, *, cwd, env=None):
    result = subprocess.run(args, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='hibana-distribution-') as tmp:
        work = Path(tmp)
        source = work / 'source'
        source.mkdir()
        for name in ('pyproject.toml', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md'):
            shutil.copy2(root / name, source / name)
        shutil.copytree(root / 'hibana', source / 'hibana',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.so'))
        artifacts = work / 'artifacts'
        artifacts.mkdir()
        run([sys.executable, '-c', 'from setuptools.build_meta import build_sdist; build_sdist("../artifacts")'], cwd=source)
        sdist = next(artifacts.glob('*.tar.gz'))
        with tarfile.open(sdist) as archive:
            archive.extractall(work / 'unpacked', filter='data')
        unpacked = next((work / 'unpacked').iterdir())
        run([sys.executable, '-c', 'from setuptools.build_meta import build_wheel; build_wheel("../../artifacts")'], cwd=unpacked)
        wheel = next(artifacts.glob('*.whl'))
        required = ['hibana/kernels/csrc/fp8_gemv.cu', 'hibana/kernels/csrc/w3_gemm.cu',
                    'hibana/kernels/csrc/ple_gather.cpp',
                    'hibana/kernels/csrc/ggml_codec.cuh',
                    'hibana/kernels/csrc/nvfp4.cuh', 'hibana/kernels/csrc/nvfp4_moe.cu',
                    'hibana/kernels/qsa/csrc/query_prep.cu',
                    'hibana/kernels/qsa/csrc/compression.cu',
                    'hibana/kernels/qsa/csrc/topk_pages.cu',
                    'hibana/kernels/qsa/csrc/LICENSE.sglang',
                    'hibana/kernels/qsa/LICENSE.vllm',
                    'hibana/v1/models/glm54/target/kernels/csrc/mla_prefill_sm121.cu',
                    'hibana/v1/models/glm54/target/kernels/csrc/moe_nvfp4.cu',
                    'hibana/v1/models/glm54/target/kernels/csrc/moe_nvfp4.cuh',
                    'hibana/v1/models/glm54/target/kernels/csrc/moe_LICENSE.txt',
                    'hibana/v1/models/glm54/target/kernels/csrc/prefill_bf16.cu',
                    'hibana/v1/models/glm54/target/kernels/csrc/prefill_bf16.cuh',
                    'hibana/v1/models/glm54/target/kernels/csrc/prefill_ring.cu',
                    'hibana/v1/models/glm54/target/kernels/csrc/prefill_ring.cuh',
                    'hibana/v1/models/nemochonk/target/kernels/csrc/gdp_verify.cu',
                    'hibana/v1/models/nemochonk/target/kernels/csrc/mxfp4_moe_prefill.cu',
                    'hibana/benchmark_data/request_state_7aebbe6.txt']
        with zipfile.ZipFile(wheel) as archive:
            for name in required:
                assert archive.read(name) == (root / name).read_bytes(), f'missing or changed wheel asset: {name}'
            notices = [name for name in archive.namelist() if name.endswith('/THIRD_PARTY_NOTICES.md')]
            assert len(notices) == 1 and archive.read(notices[0]) == (root / 'THIRD_PARTY_NOTICES.md').read_bytes()
        installed = work / 'installed'
        run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target', str(installed), str(wheel)], cwd=work)
        env = {**os.environ, 'PYTHONPATH': str(installed), 'CUDA_VISIBLE_DEVICES': ''}
        run([sys.executable, '-c',
             'from hibana.kernels.fp8_gemv_cuda import _SRC; assert _SRC.is_file(); '
             'from hibana.v1.models.glm54.target.kernels.prefill_bf16 import _SRC, _HEADER; '
             'assert _SRC.is_file() and _HEADER.is_file(); '
             'from hibana.kernels.qsa.prefill import PrefillKernels; '
             'from hibana.benchmark_workloads import materialize; '
             'assert len(materialize(lambda text: list(text.encode()), "code", 10000)) == 10000'], cwd=work, env=env)
        run([sys.executable, '-m', 'hibana', '--help'], cwd=work, env=env)
        run([sys.executable, '-c', '''
import torch
from hibana.kernels.w3 import pack, dequantize
from hibana.weights.modelopt import Nvfp4Linear, swizzle_block_scales
from hibana.weights.w3_checkpoint import CalibratedWeights
from hibana.weights.w3_calibration import quantize
from hibana.weights.ggml import GgmlLinear
linear = Nvfp4Linear(weight=torch.full((128, 64), 0x22, dtype=torch.uint8),
    weight_scale_swizzled=swizzle_block_scales(torch.ones(128, 8)),
    alpha=torch.tensor(2.), input_scale_inv=torch.tensor(.5), out_features=128, in_features=128)
weight = linear.dequantize()
assert torch.equal(weight, torch.ones(128, 128))
assert torch.isfinite(dequantize(pack(weight))).all()
iq2 = torch.zeros(1, 1, 66, dtype=torch.uint8)
iq2[..., :2] = torch.tensor([1.], dtype=torch.float16).view(torch.uint8)
assert torch.equal(GgmlLinear(iq2, "IQ2_XXS").dequantize(), torch.ones(1, 256))
'''], cwd=work, env=env)
    print('Source distribution, wheel assets, installed CUDA loader and CLI passed.')


if __name__ == '__main__':
    main()
