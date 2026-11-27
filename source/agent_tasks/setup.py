from setuptools import find_packages, setup

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # generic
    "psutil",
    "numpy>=1.26.0",
    "torch==2.11.0",
    "torchvision==0.26.0",
    # basic logger
    "tensorboard",
    # "pybullet",
    # "rosbags",
    # "pinocchio=3.1.0",
    "pytorch-kinematics"
]

# Installation operation
setup(
    name="agent_tasks",
    packages=find_packages(),
    author="zzr",
    maintainer="zzr",
    url="",
    version="0.1.0",
    description="SCUT Robot Lab, Agent Tasks",
    keywords="Wheelbipe, Reinforcement Learning, Agent Tasks",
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