from setuptools import setup, find_packages

setup(
    name="PA-Fundus-at-Edge",
    version="1.0.0",
    description="tbd",
    author="tbd",  # Replace with your name
    author_email="name@students.uni-marburg.de",#change emails
    packages=find_packages(include=["src", "src.*"]),#is there even src.*?
    install_requires=[
        "coloredlogs==15.0.1",
        "flatbuffers==24.3.25",
        "humanfriendly==10.0",
        "mpmath==1.3.0",
        "numpy==2.1.3",
        "onnx==1.17.0",
        "onnxruntime==1.20.1",
        "opencv-python==4.10.0.84",
        "packaging==24.2",
        "protobuf==5.28.3",
        "PyYAML==6.0.2",
        "sympy==1.13.3",
    ],
    #python_requires=">=3.7",  # Specify the Python version
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",  # Adjust license type if needed
        "Operating System :: OS Independent",
    ],
)
