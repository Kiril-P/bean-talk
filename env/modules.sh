# Source this on the cluster before building: `source env/modules.sh`
# Pin exact versions once we know what SciTech offers (`module avail`).
module purge
module load gcc        # TODO: pin version, e.g. gcc/12.2.0
module load openmpi    # TODO: pin version
# module load cuda     # only for the CUDA build; TODO: pin version
module load cmake      # if the cluster provides it
