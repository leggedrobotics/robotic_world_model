#!/usr/bin/env bash

#==
# Configurations
#==

# Exits if error occurs
set -e

# Set tab-spaces
tabs 4

# get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# the project and the RSL-RL checkout it trains with
PROJECT_DIR="$( cd "$SCRIPT_DIR/../.." >/dev/null 2>&1 && pwd )"
RSL_RL_DIR="$( cd "$PROJECT_DIR/../rsl_rl_rwm" >/dev/null 2>&1 && pwd )"
# the docker image of the project
IMAGE_NAME=isaac-lab-rwm

#==
# Functions
#==

# Function to check if the docker image exists
check_image_exists() {
    image_name="$1"
    if ! docker image inspect $image_name &> /dev/null; then
        echo "[Error] The '$image_name' image does not exist!" >&2;
        echo "[Error] Build it with 'docker compose --file docker/docker-compose.yaml --env-file docker/.env.base build'." >&2;
        exit 1
    fi
}

# Checks if a singularity image exists on the remote host, exits if it does not
check_singularity_image_exists() {
    image_name="$1"
    if ! ssh "$CLUSTER_LOGIN" "[ -f $CLUSTER_SIF_PATH/$image_name.tar ]"; then
        echo "[Error] The '$image_name' image does not exist on the remote host $CLUSTER_LOGIN!" >&2;
        exit 1
    fi
}

# Print the usage of the script
help() {
    echo -e "\nusage: $(basename "$0") [-h] <command> [<job_args>...] -- Utility for interfacing between the project and compute clusters."
    echo -e "\noptions:"
    echo -e "  -h              Display this help message."
    echo -e "\ncommands:"
    echo -e "  push              Push the docker image to the cluster."
    echo -e "  job [<job_args>]  Submit a job to the cluster."
    echo -e "\nwhere:"
    echo -e "  <job_args> are the arguments of the 'isaaclab' command line interface, e.g. 'train --rl_library rsl_rl --task <task>'."
    echo -e "\n" >&2
}

# Parse options
while getopts ":h" opt; do
    case ${opt} in
        h )
            help
            exit 0
            ;;
        \? )
            echo "Invalid option: -$OPTARG" >&2
            help
            exit 1
            ;;
    esac
done
shift $((OPTIND -1))

# Check for command
if [ $# -lt 1 ]; then
    echo "Error: Command is required." >&2
    help
    exit 1
fi

command=$1
shift

case $command in
    push)
        if [ $# -gt 0 ]; then
            echo "Error: Too many arguments for push command." >&2
            help
            exit 1
        fi
        echo "Executing push command"
        if ! command -v apptainer &> /dev/null; then
            echo "[INFO] Exiting because apptainer was not installed"
            echo "[INFO] You may follow the installation procedure from here: https://apptainer.org/docs/admin/main/installation.html#install-ubuntu-packages"
            exit
        fi
        # Check if Docker image exists
        check_image_exists $IMAGE_NAME:latest
        # source env file to get cluster login and path information
        source $SCRIPT_DIR/.env.cluster
        # make sure exports directory exists
        mkdir -p /$SCRIPT_DIR/exports
        # clear old exports for the image
        rm -rf /$SCRIPT_DIR/exports/$IMAGE_NAME*
        # create singularity image
        # NOTE: we create the singularity image as non-root user to allow for more flexibility. If this causes
        # issues, remove the --fakeroot flag and open an issue on the IsaacLab repository.
        cd /$SCRIPT_DIR/exports
        APPTAINER_NOHTTPS=1 apptainer build --sandbox --fakeroot $IMAGE_NAME.sif docker-daemon://$IMAGE_NAME:latest
        # tar image (faster to send single file as opposed to directory with many files)
        tar -cvf /$SCRIPT_DIR/exports/$IMAGE_NAME.tar $IMAGE_NAME.sif
        # make sure target directory exists
        ssh $CLUSTER_LOGIN "mkdir -p $CLUSTER_SIF_PATH"
        # send image to cluster
        scp $SCRIPT_DIR/exports/$IMAGE_NAME.tar $CLUSTER_LOGIN:$CLUSTER_SIF_PATH/$IMAGE_NAME.tar
        ;;
    job)
        job_args="$@"
        echo "[INFO] Executing job command"
        [ -n "$job_args" ] && echo -e "\tJob arguments: $job_args"
        source $SCRIPT_DIR/.env.cluster
        # Get current date and time
        current_datetime=$(date +"%Y%m%d_%H%M%S")
        # Append current date and time to the code directory
        CLUSTER_CODE_DIR="${CLUSTER_PROJECT_DIR}_${current_datetime}"
        # Check if singularity image exists on the remote host
        check_singularity_image_exists $IMAGE_NAME
        # make sure target directory exists
        ssh $CLUSTER_LOGIN "mkdir -p $CLUSTER_CODE_DIR"
        # Sync the project and the RSL-RL checkout
        echo "[INFO] Syncing the project and RSL-RL code..."
        rsync -rh --exclude="*.git*" --filter=':- .dockerignore' $PROJECT_DIR $RSL_RL_DIR $CLUSTER_LOGIN:$CLUSTER_CODE_DIR
        # execute job script
        echo "[INFO] Executing job script..."
        ssh $CLUSTER_LOGIN "cd $CLUSTER_CODE_DIR && bash $CLUSTER_CODE_DIR/$(basename $PROJECT_DIR)/docker/cluster/submit_job_slurm.sh \"$CLUSTER_CODE_DIR\" \"$IMAGE_NAME\" $job_args"
        ;;
    *)
        echo "Error: Invalid command: $command" >&2
        help
        exit 1
        ;;
esac
