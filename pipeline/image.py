"""The GPU image of every remote function.

The image is built from the commands below, the same that created the image the paper's runs used; pinned
packages are vLLM, transformers, math-verify, langdetect, nltk and flash-linear-attention, and the complete package
list of the original image is environment/gpu-pip-freeze.txt.
"""
import os
import modal
from config import ENGINE,GEOMETRY,SELF_CONTAINED


def base_image():
    if SELF_CONTAINED['dependency_image_id'] and not os.environ.get('WSP_BUILD_IMAGE'):   # WSP_IMAGE_ID names an image you already built
        return modal.Image.from_id(SELF_CONTAINED['dependency_image_id'])
    return (modal.Image.debian_slim(python_version='3.11')
        .pip_install(f"vllm=={ENGINE['vllm']}",f"transformers=={ENGINE['transformers']}",f"math-verify=={ENGINE['math_verify']}",'datasets','scipy','accelerate')
        .pip_install('absl-py','langdetect==1.0.9','nltk==3.9.2','immutabledict',GEOMETRY['solver_package'])
        .pip_install(ENGINE['fla_package'])
        .run_commands('python -m nltk.downloader -d /opt/nltk_data punkt punkt_tab')
        .env({'HF_HOME':'/campaign/cache/huggingface','TOKENIZERS_PARALLELISM':'false','VLLM_WORKER_MULTIPROC_METHOD':'spawn',
              'VLLM_USE_FLASHINFER_SAMPLER':str(int(ENGINE['use_flashinfer_sampler'])),'OMP_NUM_THREADS':str(ENGINE['omp_num_threads']),'NLTK_DATA':'/opt/nltk_data'}))
