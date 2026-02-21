from setuptools import setup, find_packages

setup(
    name="mirage",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "click>=8.1.0",
        "rich>=13.0.0",
        "faker>=19.0.0",
        "pytz>=2023.3",
        "google-generativeai>=0.5.0",
    ],
    entry_points={
        "console_scripts": [
            "mirage=src.cli:main",
        ],
    },
)
