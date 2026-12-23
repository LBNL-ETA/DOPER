"""
Setup file for the Distributed Optimal and Predictive Energy Resources.
"""

import json
import setuptools


# description
with open('README.md', 'r', encoding='utf8') as f:
    long_description = f.read()

# requirements
with open('requirements.txt', 'r', encoding='utf8') as f:
    install_requires = f.read().splitlines()

# version
with open('doper/__init__.py', 'r', encoding='utf8') as f:
    version = json.loads(f.read().split('__version__ = ')[1].split('\n')[0])

setuptools.setup(
    name="DOPER",
    version=version,
    author="Gehbauer, Christoph",
    description="Distributed Optimal and Predictive Energy Resources",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license_files = ['license.txt'],
    url="https://github.com/LBNL-ETA/DOPER",
    project_urls={
        "Bug Tracker": "https://github.com/LBNL-ETA/DOPER/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    packages=['doper', 'doper.fcDyn'],
    package_data={'': ['*.txt.', '*.md'],
                  'doper': ['models/*',
                            'solvers/*',
                            'solvers/Linux64/*',
                            'solvers/Windows64/*',
                            'data/*',
                            'examples/*',
                            'resources/*',
                            'resources/pwl/*',
                            'fcDyn/*']},
    include_package_data=True,
    python_requires=">=3.6",
    install_requires=install_requires,
    # entry_points={
    #     'console_scripts': [
    #         'doper-setup-solvers=doper.solvers.install:install_solvers',
    #     ],
    # },
)
