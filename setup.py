from setuptools import setup, find_packages

setup(
    name="stitch_lab",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    py_modules=["config", "coord", "eval", "eval_alternative", "rotate", "sam", "util_clip"],
)