#!/bin/bash
# Set dst repo here.
repo=$1
mkdir ../${repo}
mkdir ../${repo}/scripts
mkdir ../${repo}/configs
mkdir ../${repo}/utils
mkdir ../${repo}/engine
mkdir ../${repo}/losses
# mkdir ../${repo}/tutorials
mkdir ../${repo}/tools
mkdir ../${repo}/models
mkdir ../${repo}/models/backbones
mkdir ../${repo}/models/birefnetv2
mkdir ../${repo}/models/modules

echo "$(pwd) -> ../${repo}"
# cp ./*.sh ../${repo}
cp ./*.py ../${repo}
cp ./scripts/*.sh ../${repo}/scripts
cp ./configs/*.py ../${repo}/configs
cp ./utils/*.py ../${repo}/utils
cp ./engine/*.py ../${repo}/engine
cp ./losses/*.py ../${repo}/losses
# cp ./tutorials/*.ipynb ../${repo}/tutorials
cp ./tools/*.py ../${repo}/tools
# cp ./tools/*.ipynb ../${repo}/tools
cp ./models/*.py ../${repo}/models
cp ./models/backbones/*.py ../${repo}/models/backbones
cp ./models/birefnetv2/*.py ../${repo}/models/birefnetv2
cp ./models/modules/*.py ../${repo}/models/modules
cp -r ./.git* ../${repo}
