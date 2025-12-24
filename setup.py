"""
Setup файл для проекта
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="learning-path-analyzer",
    version="1.0.0",
    author="Ваше Имя",
    author_email="ваш.email@example.com",
    description="Анализатор пути обучения студентов на основе логов LMS",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ваш-username/learning-path-analyzer",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Education",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.5.0",
        "scikit-learn>=1.1.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.12.0",
        "plotly>=5.10.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.2.0",
            "pytest-cov>=4.0.0",
            "flake8>=6.0.0",
            "black>=23.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "lpa-analyze=scripts.run_analysis:main",
            "lpa-generate-data=scripts.generate_sample_data:main",
        ],
    },
    include_package_data=True,
)