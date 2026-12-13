from setuptools import find_packages
from setuptools import setup

setup(

    name="gcmacl",

    version="1.0.0",

    description=(
        "Global Context Cross-Modal Adaptive Contrastive Learning "
        "for Multimodal Sentiment Analysis"
    ),

    author="Research Implementation",

    python_requires=">=3.10",

    packages=find_packages(),

    include_package_data=True,

    install_requires=[

        "torch",

        "torchvision",

        "torchaudio",

        "transformers",

        "tokenizers",

        "timm",

        "numpy",

        "pandas",

        "scikit-learn",

        "scipy",

        "Pillow",

        "opencv-python",

        "emoji",

        "tqdm",

        "PyYAML",

        "tensorboard",

        "matplotlib",

    ],

)