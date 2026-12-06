# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

ARG ISAACLAB_BASE_IMAGE_ARG

# we use the basic isaaclab image as the base
FROM ${ISAACLAB_BASE_IMAGE_ARG} AS base

# Path to the project and to the RSL-RL checkout it trains with
ARG DOCKER_PROJECT_PATH_ARG
ARG DOCKER_RSL_RL_PATH_ARG
ENV DOCKER_PROJECT_PATH=${DOCKER_PROJECT_PATH_ARG}
ENV DOCKER_RSL_RL_PATH=${DOCKER_RSL_RL_PATH_ARG}

# Copy the RSL-RL checkout and the project (files to exclude are defined in .dockerignore)
COPY --chown=isaaclab:isaaclab --from=rsl_rl . ${DOCKER_RSL_RL_PATH}
COPY --chown=isaaclab:isaaclab . ${DOCKER_PROJECT_PATH}

# Replace the released RSL-RL with the checkout and install the project
RUN uv pip uninstall rsl-rl-lib-extras && \
    uv pip install --no-deps -e ${DOCKER_RSL_RL_PATH} -e ${DOCKER_PROJECT_PATH}

# Install the video extra of Isaac Lab, which the base image leaves out, to record videos on the cluster
RUN uv pip install "moviepy>=1.0.3,<2.0.0.dev0"

# make working directory as the project directory
# this is the default directory when the container is run
WORKDIR ${DOCKER_PROJECT_PATH}
