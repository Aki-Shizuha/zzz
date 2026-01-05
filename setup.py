"""
Setup script for Landmark-to-Blendshape Transformer package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    with open(requirements_file, 'r') as f:
        requirements = [
            line.strip() for line in f
            if line.strip() and not line.startswith('#')
        ]

setup(
    name="landmark-blendshape-transformer",
    version="0.1.0",
    author="Landmark-Blendshape Transformer Team",
    description="Deep learning system for converting facial landmarks to blendshape weights using transformer architecture",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/landmark-blendshape-transformer",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.3.0',
            'black>=23.3.0',
            'flake8>=6.0.0',
        ],
        'mediapipe': [
            'mediapipe>=0.10.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'landmark-blendshape-train=scripts.train:main',
            'landmark-blendshape-eval=scripts.evaluate:main',
            'landmark-blendshape-infer=scripts.inference:main',
        ],
    },
)
