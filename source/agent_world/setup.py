"""Installation script for the 'agent_world' python package."""
from setuptools import find_packages, setup

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "psutil",
]

# Installation operation
setup(
    name="agent_world",
    packages=find_packages(),
    author="zzr",
    maintainer="zzr",
    url="",
    version="0.1.0",
    description="SCUT Robot Lab, Agent World",
    keywords="Wheelbipe, Reinforcement Learning, Agent World",
    install_requires=INSTALL_REQUIRES,
    license="MIT",
    include_package_data=True,
    python_requires=">=3.12,<3.13",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.12",
        "Isaac Sim :: 6.2.0",
    ],
    zip_safe=False,
)