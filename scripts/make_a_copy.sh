#!/bin/bash
# Example: ./scripts/make_a_copy.sh BiRefNet-V2_copy
# Set dst repo here.
repo=$1
mkdir -p ../${repo}
mkdir -p ../${repo}/scripts
mkdir -p ../${repo}/configs
mkdir -p ../${repo}/utils
mkdir -p ../${repo}/engine
mkdir -p ../${repo}/losses
mkdir -p ../${repo}/tools
mkdir -p ../${repo}/models
mkdir -p ../${repo}/models/backbones
mkdir -p ../${repo}/models/birefnet_v2
mkdir -p ../${repo}/models/modules
mkdir -p ../${repo}/models/outward_ref

echo "$(pwd) -> ../${repo}"
cp ./*.py ../${repo}
cp ./scripts/*.sh ../${repo}/scripts
cp ./configs/*.py ../${repo}/configs
cp ./utils/*.py ../${repo}/utils
cp ./engine/*.py ../${repo}/engine
cp ./losses/*.py ../${repo}/losses
cp ./tools/*.py ../${repo}/tools
cp ./models/*.py ../${repo}/models
cp ./models/backbones/*.py ../${repo}/models/backbones
cp ./models/birefnet_v2/*.py ../${repo}/models/birefnet_v2
cp ./models/modules/*.py ../${repo}/models/modules
cp ./models/outward_ref/*.py ../${repo}/models/outward_ref
